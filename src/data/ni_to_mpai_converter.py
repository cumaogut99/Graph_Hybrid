"""
NI Format → MPAI Converter

Converts NI TDM/TDX and TDMS files to MPAI directory format.
Matches the CsvToMpaiConverter interface for drop-in use in DataLoader.

Supported formats
-----------------
*.tdm / *.tdx  — NI DIAdem (XML header + binary payload)
*.tdms         — NI Technical Data Management Streaming (requires nptdms)

Time axis
---------
MPAI stores every channel on one time base. It comes from, in order:
a new time column the user asked for (sampling frequency from the import
dialog), the chosen or detected time channel, the waveform timing
(wf_start_offset / wf_increment) of the longest channel, the sampling
frequency setting, 1000 Hz. Channels with another length (other groups,
other rates) are interpolated onto it from their own time.
"""

import os
import time
import logging
import numpy as np
from typing import Dict, Any, List, Optional
from PyQt5.QtCore import QObject, pyqtSignal as Signal

logger = logging.getLogger(__name__)

_CHUNK_ROWS = 500_000

# Name of the time column made when the file has no time channel
SYNTHETIC_TIME = 'time'

# Channel names (without "Group/") taken as the time channel
_TIME_NAMES = {'time', 't', 'timestamp', 'zeit', 'x_value', 'xval', 'x', 'elapsed', 't_s', 'zaman'}
_TIME_WORDS = ('time', 'zeit', 'zaman')

# "Zaman Birimi" of the import dialog -> factor to seconds
_TIME_UNIT_FACTORS = {'saniye': 1.0, 'milisaniye': 1e-3, 'mikrosaniye': 1e-6, 'nanosaniye': 1e-9}


def open_ni_reader(path: str):
    """TdmReader or TdmsReader for *path*."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.tdm', '.tdx'):
        from src.data.tdm_reader import TdmReader
        return TdmReader(path)
    if ext == '.tdms':
        from src.data.tdms_reader import TdmsReader
        if not TdmsReader.is_available():
            raise ImportError(
                "TDMS desteği için nptdms gereklidir.\n"
                "Kurulum: pip install nptdms"
            )
        return TdmsReader(path)
    raise ValueError(f"Desteklenmeyen NI formatı: {ext}")


def _base_name(name: str) -> str:
    return name.rsplit('/', 1)[-1].strip().lower()


def find_time_channel(reader) -> Optional[str]:
    """The time channel of the file's main (longest) group, or None."""
    names = reader.get_channel_names()
    if not names:
        return None
    longest = max(reader.get_row_count(n) for n in names)
    main_group = next(reader.get_channel_group(n) for n in names if reader.get_row_count(n) == longest)
    ordered = ([n for n in names if reader.get_channel_group(n) == main_group]
               + [n for n in names if reader.get_channel_group(n) != main_group])
    for n in ordered:
        if _base_name(n) in _TIME_NAMES:
            return n
    for n in ordered:
        if any(word in _base_name(n) for word in _TIME_WORDS):
            return n
    for n in ordered:
        if reader.is_absolute_time(n):
            return n
    return None


def _group_time_channel(reader, group: str) -> Optional[str]:
    names = [n for n in reader.get_channel_names() if reader.get_channel_group(n) == group]
    for n in names:
        if _base_name(n) in _TIME_NAMES or any(w in _base_name(n) for w in _TIME_WORDS) \
                or reader.is_absolute_time(n):
            return n
    return None


def ni_preview_frame(reader, rows: int = 100):
    """
    First rows for the import dialog: the time column first (the dialog
    selects the first column by default), a computed 'time' column when the
    file has no time channel, and channels of other lengths padded.
    """
    import polars as pl
    names = reader.get_channel_names()
    n_rows = min(reader.get_row_count(), rows)
    time_col = find_time_channel(reader)
    data: Dict[str, list] = {}
    if time_col is None and names:
        longest = max(names, key=reader.get_row_count)
        start, step = reader.get_waveform_timing(longest) or (0.0, 1.0 / 1000.0)
        data[SYNTHETIC_TIME] = (start + step * np.arange(n_rows)).tolist()
    for name in ([time_col] if time_col else []) + [n for n in names if n != time_col]:
        try:
            values = reader.read_channel(name, start=0, count=n_rows).tolist()
        except Exception as exc:
            logger.warning("NI preview channel '%s' failed: %s", name, exc)
            values = []
        data[name] = values + [None] * (n_rows - len(values))
    return pl.DataFrame(data)


class NiToMpaiConverter(QObject):
    """Convert NI TDM/TDX or TDMS file to MPAI directory format."""

    # Part of the NI cache key: MPAIs converted by older code are not reused
    CONVERTER_VERSION = 2

    progress            = Signal(str, int)   # message, percentage 0-100
    finished            = Signal(str)         # output_path on success
    error               = Signal(str)         # error description on failure
    statistics_computed = Signal(dict)        # optional — kept for API compat

    def __init__(
        self,
        source_path: str,
        mpai_path:   str,
        settings:    Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.source_path = source_path
        self.mpai_path   = mpai_path
        self.settings    = settings or {}
        self.cancelled   = False
        self._converter  = None           # active reader ref for cancel()
        self.metrics:    Dict[str, Any] = {}
        # True when the time column holds absolute times (epoch seconds);
        # the loader enables the datetime axis from this
        self.time_is_datetime = False

    # ------------------------------------------------------------------
    def cancel(self):
        self.cancelled = True

    # ------------------------------------------------------------------
    def convert(self) -> bool:
        reader = None
        try:
            t0 = time.time()
            if not os.path.exists(self.source_path):
                raise FileNotFoundError(f"Source file not found: {self.source_path}")

            self.progress.emit("Dosya açılıyor...", 2)
            reader = open_ni_reader(self.source_path)
            self._converter = reader

            channel_names = reader.get_channel_names()
            if not channel_names:
                raise ValueError("Dosyada hiç kanal bulunamadı")

            plan = self._time_plan(reader, channel_names)
            row_count = plan['rows']
            logger.info("[NI→MPAI] %d kanal, %d satır, zaman: %s",
                        len(channel_names), row_count, plan['source'])
            self.progress.emit(f"{len(channel_names)} kanal, {row_count:,} satır bulundu", 5)

            self.progress.emit("MPAI formatına yazılıyor...", 10)
            rows_written = self._write_mpai(reader, channel_names, plan)

            self.progress.emit("Tamamlanıyor...", 95)
            elapsed = time.time() - t0
            self.metrics = {
                'rows':          rows_written,
                'columns':       len(channel_names) + (0 if plan['channel'] else 1),
                'elapsed_sec':   elapsed,
                'sampling_freq': plan['rate'],
            }
            logger.info("[NI→MPAI] Dönüşüm tamam: %d satır, %.1fs", rows_written, elapsed)
            self.progress.emit("Dönüşüm tamamlandı!", 100)
            self.finished.emit(self.mpai_path)
            return True

        except Exception as exc:
            logger.exception("[NI→MPAI] Dönüşüm başarısız")
            self.error.emit(str(exc))
            return False
        finally:
            if reader is not None and hasattr(reader, 'close'):
                reader.close()

    # ------------------------------------------------------------------
    def _time_plan(self, reader, names: List[str]) -> Dict[str, Any]:
        """
        Where the time column comes from:
            channel:  name of the file's time channel, or None (computed)
            column:   name of the time column in the MPAI
            rows:     rows of the MPAI
            start, step: computed time (channel None)
            rate:     sampling frequency in the MPAI header
        """
        longest = max(names, key=reader.get_row_count)
        rows = reader.get_row_count(longest)
        settings_fs = float(self.settings.get('sampling_frequency', 0) or 0)

        if self.settings.get('create_custom_time'):
            fs = settings_fs if settings_fs > 0 else 1000.0
            column = self.settings.get('new_time_column_name') or 'time_generated'
            return {'channel': None, 'column': column, 'rows': rows, 'start': 0.0,
                    'step': 1.0 / fs, 'rate': fs, 'source': f'yeni kolon, {fs:g} Hz'}

        requested = self.settings.get('time_column', '')
        channel = requested if requested in names else find_time_channel(reader)
        if channel is not None:
            rows = reader.get_row_count(channel)
            self.time_is_datetime = reader.is_absolute_time(channel)
            preview = self._time_values(reader, channel, 0, min(rows, 500))
            diffs = np.diff(preview)
            diffs = diffs[diffs > 0]
            rate = 1.0 / float(np.median(diffs)) if len(diffs) else (settings_fs or 1000.0)
            return {'channel': channel, 'column': channel, 'rows': rows, 'rate': rate,
                    'source': f"kanal '{channel}'"}

        wf = reader.get_waveform_timing(longest)
        if wf is not None and wf[1] > 0:
            start, step = wf
            source = f"dalga formu, {1.0 / step:g} Hz"
        else:
            fs = settings_fs if settings_fs > 0 else 1000.0
            start, step = 0.0, 1.0 / fs
            source = f"{fs:g} Hz (zaman bilgisi yok)"
        return {'channel': None, 'column': SYNTHETIC_TIME, 'rows': rows, 'start': start,
                'step': step, 'rate': 1.0 / step, 'source': source}

    def _time_values(self, reader, channel: str, start: int, count: int) -> np.ndarray:
        values = np.asarray(reader.read_channel(channel, start=start, count=count), dtype=np.float64)
        if not reader.is_absolute_time(channel):
            values = values * _TIME_UNIT_FACTORS.get(self.settings.get('time_unit'), 1.0)
        return values

    def _channel_time(self, reader, name: str, plan: Dict[str, Any]) -> Optional[np.ndarray]:
        """Full time of a channel whose length differs from the time base."""
        n = reader.get_row_count(name)
        group_time = _group_time_channel(reader, reader.get_channel_group(name))
        if group_time is not None and group_time != plan['channel'] and reader.get_row_count(group_time) == n:
            return self._time_values(reader, group_time, 0, n)
        wf = reader.get_waveform_timing(name)
        if wf is not None and wf[1] > 0 and plan['channel'] is None:
            return wf[0] + wf[1] * np.arange(n, dtype=np.float64)
        return None

    # ------------------------------------------------------------------
    def _write_mpai(self, reader, names: List[str], plan: Dict[str, Any]) -> int:
        from src.data.data_engine import MpaiStreamWriter

        rows = plan['rows']
        time_col = plan['channel']
        columns = [plan['column']] + [n for n in names if n != time_col]

        # Channels of another length: interpolated from their own time,
        # padded with their last value when they have none
        resampled: Dict[str, tuple] = {}
        for name in columns[1:]:
            n = reader.get_row_count(name)
            if n == rows:
                continue
            ch_time = self._channel_time(reader, name, plan)
            values = np.asarray(reader.read_channel(name), dtype=np.float64)
            if ch_time is not None and len(ch_time) == len(values) and len(values):
                resampled[name] = (ch_time, values)
                logger.info("[NI→MPAI] '%s' (%d satır) zaman eksenine enterpole ediliyor", name, n)
            else:
                resampled[name] = (None, values)
                logger.warning("[NI→MPAI] '%s' %d satır (zaman: %d) ve kendi zamanı yok: "
                               "eksik satırlar son değerle dolduruluyor", name, n, rows)

        start_time = 0.0
        if time_col is not None and rows > 0:
            first = self._time_values(reader, time_col, 0, 1)
            if len(first) and np.isfinite(first[0]):
                start_time = float(first[0])
        else:
            start_time = plan['start']

        writer = MpaiStreamWriter(self.mpai_path)
        writer.initialize(columns, plan['rate'], start_time=start_time, overwrite=True)
        rows_done = 0
        try:
            for chunk_start in range(0, max(rows, 1), _CHUNK_ROWS):
                if self.cancelled:
                    break
                chunk_len = min(_CHUNK_ROWS, rows - chunk_start)
                if chunk_len <= 0:
                    break
                chunk: Dict[str, np.ndarray] = {}
                if time_col is None:
                    t = plan['start'] + plan['step'] * np.arange(chunk_start, chunk_start + chunk_len, dtype=np.float64)
                else:
                    t = self._time_values(reader, time_col, chunk_start, chunk_len)
                chunk[plan['column']] = t

                for name in columns[1:]:
                    try:
                        if name in resampled:
                            ch_time, values = resampled[name]
                            if ch_time is not None:
                                arr = np.interp(t, ch_time, values)
                            else:
                                arr = values[chunk_start:chunk_start + chunk_len]
                                if len(arr) < chunk_len:
                                    fill = values[-1] if len(values) else 0.0
                                    arr = np.concatenate([arr, np.full(chunk_len - len(arr), fill)])
                        else:
                            arr = reader.read_channel(name, start=chunk_start, count=chunk_len)
                    except Exception as exc:
                        logger.warning("[NI→MPAI] Kanal '%s' okunamadı, sıfır dolduruldu: %s", name, exc)
                        arr = np.zeros(chunk_len, dtype=np.float64)
                    arr = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                    chunk[name] = arr

                writer.write_chunk(chunk)
                rows_done += chunk_len
                pct = 10 + int((rows_done / max(rows, 1)) * 83)
                self.progress.emit(f"Yazılıyor... ({rows_done:,} / {rows:,} satır)", pct)
        finally:
            writer.close()

        logger.info("[NI→MPAI] %d satır yazıldı → %s", rows_done, self.mpai_path)
        return rows_done

    # ------------------------------------------------------------------
    def get_metrics(self) -> Dict[str, Any]:
        return self.metrics.copy()
