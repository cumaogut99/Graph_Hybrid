"""
TDMS File Reader

Wraps the nptdms library to expose NI Technical Data Management Streaming
files with the same interface as TdmReader.

Install dependency::

    pip install nptdms

"""

import os
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    from nptdms import TdmsFile as _TdmsFile
    HAS_NPTDMS = True
except ImportError:
    HAS_NPTDMS = False
    logger.warning("[TDMS] nptdms not installed — TDMS support unavailable. "
                   "Install with: pip install nptdms")


class TdmsReader:
    """
    Read NI TDMS files.

    Numeric and timestamp channels are listed; timestamps are read as seconds
    since 1970-01-01 UTC. Text channels cannot be plotted and are left out.

    Usage::

        reader = TdmsReader('data.tdms')
        names  = reader.get_channel_names()       # ['Group/Chan', ...]
        arr    = reader.read_channel('Group/Chan')
        d      = reader.to_dict()
        reader.close()
    """

    def __init__(self, tdms_path: str):
        if not HAS_NPTDMS:
            raise ImportError(
                "nptdms is required for TDMS support.\n"
                "Install it with:  pip install nptdms"
            )
        if not os.path.exists(tdms_path):
            raise FileNotFoundError(f"TDMS file not found: {tdms_path}")

        self.tdms_path = tdms_path
        self._channels: Dict[str, dict] = {}
        # Streaming mode: data is read on request. Opened once; reopening for
        # every chunk re-read the file's metadata each time.
        self._file = None
        self._scan()

    # ------------------------------------------------------------------
    def _open(self):
        if self._file is None:
            self._file = _TdmsFile.open(self.tdms_path)
        return self._file

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _scan(self):
        """Collect channel metadata without loading data arrays."""
        f = self._open()
        for group in f.groups():
            gname = group.name
            for ch in group.channels():
                cname = ch.name
                full  = f"{gname}/{cname}"
                kind  = ch.dtype.kind if ch.dtype is not None else 'O'
                if kind not in 'biufM':
                    logger.info("[TDMS] Skipping channel '%s': %s values cannot be plotted",
                                full, ch.dtype)
                    continue
                try:
                    n = len(ch)
                except Exception:
                    n = 0
                props = dict(ch.properties)
                info = {
                    'group':      gname,
                    'channel':    cname,
                    'count':      n,
                    'is_time':    kind == 'M',
                    'unit':       str(props.get('unit_string', '') or ''),
                }
                increment = props.get('wf_increment')
                if increment:
                    try:
                        info['wf'] = (float(props.get('wf_start_offset', 0.0) or 0.0), float(increment))
                    except (TypeError, ValueError):
                        pass
                self._channels[full] = info

        logger.info("[TDMS] Scanned %d channels from %s",
                    len(self._channels), os.path.basename(self.tdms_path))

    # ------------------------------------------------------------------
    def get_channel_names(self) -> List[str]:
        return list(self._channels.keys())

    def get_group_names(self) -> List[str]:
        return list(dict.fromkeys(info['group'] for info in self._channels.values()))

    def get_channel_group(self, name: str) -> str:
        return self._channels.get(name, {}).get('group', '')

    def get_channel_unit(self, name: str) -> str:
        return self._channels.get(name, {}).get('unit', '')

    def get_waveform_timing(self, name: str) -> Optional[Tuple[float, float]]:
        """(start offset, increment) in seconds of a waveform channel, else None."""
        return self._channels.get(name, {}).get('wf')

    def is_absolute_time(self, name: str) -> bool:
        """True for timestamp channels (read as seconds since 1970-01-01 UTC)."""
        return bool(self._channels.get(name, {}).get('is_time'))

    def get_row_count(self, channel_name: Optional[str] = None) -> int:
        if channel_name:
            return self._channels.get(channel_name, {}).get('count', 0)
        counts = [c['count'] for c in self._channels.values() if c['count'] > 0]
        return max(counts) if counts else 0

    def read_channel(
        self,
        name: str,
        start: int = 0,
        count: Optional[int] = None,
    ) -> np.ndarray:
        """Read channel data (float64), optionally a slice [start : start+count]."""
        if name not in self._channels:
            raise KeyError(f"Channel '{name}' not found")

        info  = self._channels[name]
        total = info['count']

        if count is None:
            count = max(0, total - start)
        count = min(count, max(0, total - start))
        if count <= 0:
            return np.array([], dtype=np.float64)

        # In streaming mode ch.data is never loaded; read_data reads the slice
        ch = self._open()[info['group']][info['channel']]
        data = ch.read_data(offset=start, length=count)

        if data is None or len(data) == 0:
            return np.array([], dtype=np.float64)
        data = np.asarray(data)
        if data.dtype.kind == 'M':
            return data.astype('datetime64[ns]').astype(np.int64) / 1e9
        return data.astype(np.float64)

    def to_dict(self, max_rows: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Return all channels as {name: ndarray}."""
        result: Dict[str, np.ndarray] = {}
        for name in self._channels:
            try:
                result[name] = self.read_channel(name, count=max_rows)
            except Exception as exc:
                logger.warning("[TDMS] Skipping channel '%s': %s", name, exc)
        return result

    @staticmethod
    def is_available() -> bool:
        return HAS_NPTDMS
