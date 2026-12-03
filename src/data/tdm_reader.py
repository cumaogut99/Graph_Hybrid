"""
TDM/TDX File Reader

Reads NI DIAdem TDM/TDX file pairs (XML header + binary data).
No external dependencies required.

TDM format:
  .tdm  — XML header: channel groups, channel metadata, block references
          (may itself be a ZIP archive holding the XML)
  .tdx  — Binary payload: raw arrays at the offsets the header gives

Files written by DIAdem and LabVIEW use the NI USI layout, where every link
is an XPointer such as ``#xpointer(id("usi5") id("usi6"))``::

    tdm_channelgroup --channels--> tdm_channel --local_columns--> localcolumn
    localcolumn --values--> <type>_sequence --<values external="incN"/>-->
    <block byteOffset=.. length=(values) valueType=..> in <file url="x.tdx">

Files without tdm_channel elements are read by the older fallback parser
(_parse_legacy).
"""

import os
import re
import logging
import zipfile
import numpy as np
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_DTYPE_MAP: Dict[str, type] = {
    'eFloat64Usi': np.float64,
    'eFloat32Usi': np.float32,
    'eInt64Usi':   np.int64,
    'eInt32Usi':   np.int32,
    'eInt16Usi':   np.int16,
    'eInt8Usi':    np.int8,
    'eUInt64Usi':  np.uint64,
    'eUInt32Usi':  np.uint32,
    'eUInt16Usi':  np.uint16,
    'eUInt8Usi':   np.uint8,
}

# eTimeUsi: LabVIEW timestamp, 2**-64 fractions of a second (uint64) and
# whole seconds since 1904-01-01 UTC (int64)
_TIME_USI = 'eTimeUsi'
_LABVIEW_TO_UNIX_SECONDS = -2082844800

_XPOINTER_ID = re.compile(r'id\(\s*["\']([^"\']+)["\']\s*\)')


def _local(tag: str) -> str:
    """Strip namespace URI and return just the local element name."""
    return tag[tag.index('}') + 1:] if tag.startswith('{') else tag


def _find_all_by_local(root: ET.Element, local_name: str) -> List[ET.Element]:
    """Find all descendants whose local name equals *local_name* (namespace-agnostic)."""
    return [el for el in root.iter() if _local(el.tag) == local_name]


def _child_text(el: ET.Element, local_name: str, default: str = '') -> str:
    """Return the text of the first direct child whose local name matches."""
    for child in el:
        if _local(child.tag) == local_name:
            return (child.text or '').strip()
    return default


def _child_el(el: ET.Element, local_name: str) -> Optional[ET.Element]:
    for child in el:
        if _local(child.tag) == local_name:
            return child
    return None


def _xpointer_ids(text: str) -> List[str]:
    """Ids referenced by XPointer text: '#xpointer(id("usi5") id("usi6"))'."""
    return _XPOINTER_ID.findall(text or '')


def _numbers(text: str) -> List[float]:
    try:
        return [float(v) for v in (text or '').split()]
    except ValueError:
        return []


def _instance_attribute(el: ET.Element, name: str) -> Optional[str]:
    """Value of <instance_attributes><*_attribute name="..."> under *el*."""
    attrs = _child_el(el, 'instance_attributes')
    if attrs is None:
        return None
    for attr in attrs:
        if attr.get('name') == name:
            return (attr.text or '').strip()
    return None


def _open_tdm_xml(path: str) -> ET.Element:
    """Parse the TDM header; DIAdem can also save it ZIP-compressed."""
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                names = [n for n in zf.namelist() if not n.endswith('/')]
                if not names:
                    raise ValueError(f"Empty TDM archive: {path}")
                with zf.open(names[0]) as fh:
                    return ET.parse(fh).getroot()
        return ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid TDM XML: {exc}") from exc


class TdmReader:
    """
    Read NI TDM/TDX file pairs.

    Uses namespace-agnostic XML parsing so it works with any TDM variant
    (DIAdem, NI LabVIEW export, third-party writers, etc.).

    Usage::

        reader = TdmReader('data.tdm')   # or 'data.tdx'
        names  = reader.get_channel_names()
        arr    = reader.read_channel('Time')
        d      = reader.to_dict()
    """

    def __init__(self, path: str):
        ext = os.path.splitext(path)[1].lower()
        if ext == '.tdx':
            tdm = os.path.splitext(path)[0] + '.tdm'
            if not os.path.exists(tdm):
                raise FileNotFoundError(f"TDM header not found: {tdm}")
            self.tdm_path = tdm
            self.tdx_path = path
        else:
            self.tdm_path = path
            self.tdx_path = None  # resolved from XML

        self._channels: Dict[str, dict] = {}
        self._groups:   Dict[str, List[str]] = {}
        self._parse()

    # ------------------------------------------------------------------
    def _parse(self):
        root = _open_tdm_xml(self.tdm_path)
        if _find_all_by_local(root, 'tdm_channel'):
            self._parse_usi(root)
        else:
            self._parse_legacy(root)

    # ------------------------------------------------------------------
    def _parse_usi(self, root: ET.Element):
        """NI USI layout (DIAdem, LabVIEW)."""
        file_el = next(iter(_find_all_by_local(root, 'file')), None)
        if file_el is None:
            raise ValueError("TDM header has no <file> element (no TDX payload)")
        order = '>' if file_el.get('byteOrder', 'littleEndian') == 'bigEndian' else '<'
        if self.tdx_path is None:
            url = file_el.get('url', '')
            candidate = os.path.join(os.path.dirname(self.tdm_path), url) if url else ''
            self.tdx_path = candidate if url and os.path.exists(candidate) else \
                os.path.splitext(self.tdm_path)[0] + '.tdx'
        if not os.path.exists(self.tdx_path):
            raise FileNotFoundError(f"TDX binary file not found: {self.tdx_path}")

        # block id -> (byte offset, number of values, value type)
        blocks: Dict[str, Tuple[int, int, str]] = {}
        for blk in list(_find_all_by_local(file_el, 'block')) + list(_find_all_by_local(file_el, 'block_bdf')):
            bid = blk.get('id', '').strip()
            if bid:
                blocks[bid] = (int(blk.get('byteOffset', '0') or 0),
                               int(blk.get('length', '0') or 0),
                               blk.get('valueType', 'eFloat64Usi'))

        by_id = {el.get('id'): el for el in root.iter() if el.get('id')}

        def ref(el: ET.Element, child: str) -> Optional[ET.Element]:
            ids = _xpointer_ids(_child_text(el, child))
            return by_id.get(ids[0]) if ids else None

        names_seen: Dict[str, int] = {}
        group_els = _find_all_by_local(root, 'tdm_channelgroup')
        for g_index, group in enumerate(group_els):
            gname = _child_text(group, 'name') or f"Group {g_index + 1}"
            channel_ids = _xpointer_ids(_child_text(group, 'channels'))
            channels = [by_id[i] for i in channel_ids if i in by_id]
            for c_index, ch in enumerate(channels):
                info = self._usi_channel(ch, ref, blocks, order)
                if info is None:
                    continue
                cname = _child_text(ch, 'name') or f"Channel {c_index + 1}"
                if len(group_els) > 1:
                    cname = f"{gname}/{cname}"
                # Names must be unique (DIAdem allows duplicates)
                count = names_seen.get(cname, 0)
                names_seen[cname] = count + 1
                if count:
                    cname = f"{cname} ({count + 1})"
                info['group'] = gname
                self._channels[cname] = info
                self._groups.setdefault(gname, []).append(cname)

        logger.info("[TDM] %d channels from %d groups — TDX: %s",
                    len(self._channels), len(self._groups), os.path.basename(self.tdx_path))

    def _usi_channel(self, ch: ET.Element, ref, blocks, order: str) -> Optional[dict]:
        """Read descriptor of one tdm_channel, or None for channels that cannot be plotted."""
        name = _child_text(ch, 'name')
        lc = ref(ch, 'local_columns')
        if lc is None:
            return None
        seq = ref(lc, 'values')
        submatrix = ref(lc, 'submatrix')
        rows = int(_child_text(submatrix, 'number_of_rows', '0') or 0) if submatrix is not None else 0
        rep = _child_text(lc, 'sequence_representation', 'explicit') or 'explicit'
        if seq is None or 'string' in _local(seq.tag):
            logger.info("[TDM] Skipping channel '%s': no numeric values", name)
            return None

        info = {'unit': _child_text(ch, 'unit_string'), 'count': rows, 'is_time': False}
        increment = _instance_attribute(ch, 'wf_increment')
        if increment:
            try:
                start = float(_instance_attribute(ch, 'wf_start_offset') or 0.0)
                info['wf'] = (start, float(increment))
            except ValueError:
                pass

        values_el = _child_el(seq, 'values')
        external = values_el.get('external') if values_el is not None else None
        if external:
            if external not in blocks:
                logger.warning("[TDM] Skipping channel '%s': block %s not found", name, external)
                return None
            byte_offset, length, vtype = blocks[external]
            if vtype == _TIME_USI:
                dtype = np.dtype([('frac', order + 'u8'), ('sec', order + 'i8')])
                info['is_time'] = True
            elif vtype in _DTYPE_MAP:
                dtype = np.dtype(_DTYPE_MAP[vtype]).newbyteorder(order)
            else:
                logger.info("[TDM] Skipping channel '%s': value type %s", name, vtype)
                return None
            info.update(byte_offset=byte_offset, dtype=dtype)
            stored = length
        else:
            stored_values = _numbers(values_el.text if values_el is not None else '')
            info['inline'] = np.asarray(stored_values, dtype=np.float64)
            stored = len(stored_values)

        if rep == 'implicit_linear':
            # Two stored values: start and increment
            first_two = self._stored_values(info, 0, 2)
            if len(first_two) < 2:
                return None
            info['kind'] = 'linear'
            info['linear'] = (float(first_two[0]), float(first_two[1]))
            info.pop('dtype', None)
            info['is_time'] = False
        elif rep in ('raw_linear', 'raw_linear_calibrated'):
            params = _numbers(_child_text(lc, 'generation_parameters'))
            if len(params) < 2:
                return None
            info['kind'] = 'scaled'
            info['scale'] = (params[0], params[1])
            info['count'] = rows or stored
        elif rep in ('explicit', 'raw_polynomial', ''):
            info['kind'] = 'explicit'
            info['count'] = min(rows, stored) if rows else stored
        else:
            logger.info("[TDM] Skipping channel '%s': sequence representation %s", name, rep)
            return None

        flags_el = _child_el(lc, 'flags')
        if flags_el is not None and flags_el.get('external') in blocks:
            f_offset, _, f_type = blocks[flags_el.get('external')]
            info['flags'] = (f_offset, np.dtype(_DTYPE_MAP.get(f_type, np.uint8)).newbyteorder(order))
        return info

    def _stored_values(self, info: dict, start: int, count: int) -> np.ndarray:
        """Values as stored (raw) for a USI channel."""
        if 'inline' in info:
            return info['inline'][start:start + count]
        dtype = info['dtype']
        with open(self.tdx_path, 'rb') as fh:
            fh.seek(info['byte_offset'] + start * dtype.itemsize)
            raw = fh.read(count * dtype.itemsize)
        return np.frombuffer(raw[:len(raw) - len(raw) % dtype.itemsize], dtype=dtype)

    # ------------------------------------------------------------------
    # Fallback for files without the USI layout (kept unchanged)
    def _parse_legacy(self, root: ET.Element):
        # ----------------------------------------------------------------
        # Resolve TDX path from <include><file url="..."/></include>
        # Works regardless of namespace
        for el in root.iter():
            if _local(el.tag) == 'file':
                url = el.get('url', '')
                if url:
                    candidate = os.path.join(os.path.dirname(self.tdm_path), url)
                    if os.path.exists(candidate):
                        self.tdx_path = candidate
                break

        if self.tdx_path is None:
            self.tdx_path = os.path.splitext(self.tdm_path)[0] + '.tdx'

        if not os.path.exists(self.tdx_path):
            raise FileNotFoundError(f"TDX binary file not found: {self.tdx_path}")

        # ----------------------------------------------------------------
        # Build id → element map (all elements that carry an 'id' attribute)
        id_map: Dict[str, ET.Element] = {}
        for el in root.iter():
            eid = el.get('id', '').strip()
            if eid:
                id_map[eid] = el

        # ----------------------------------------------------------------
        # submatrix → number_of_rows per localColumn
        lc_rows: Dict[str, int] = {}
        for sm in _find_all_by_local(root, 'submatrix'):
            n_text = _child_text(sm, 'number_of_rows', '0')
            n = int(n_text or '0')
            lc_ids = _child_text(sm, 'local_columns', '')
            for lc_id in lc_ids.split():
                lc_rows[lc_id.strip()] = n

        # ----------------------------------------------------------------
        # block → binary descriptor  (supports both <block> and <block_bdf>)
        block_info: Dict[str, tuple] = {}
        for blk in list(_find_all_by_local(root, 'block')) + list(_find_all_by_local(root, 'block_bdf')):
            bid = blk.get('id', '').strip()
            if bid:
                offset = int(_child_text(blk, 'blockOffset',  '0') or '0')
                length = int(_child_text(blk, 'length',       '0') or '0')
                vtype  =    _child_text(blk, 'valueType',  'eFloat64Usi') or \
                            _child_text(blk, 'value_type', 'eFloat64Usi')
                border =    _child_text(blk, 'byteOrder',  'littleEndian') or \
                            _child_text(blk, 'byte_order', 'littleEndian')
                block_info[bid] = (offset, length, vtype or 'eFloat64Usi',
                                   border or 'littleEndian')

        # ----------------------------------------------------------------
        # localColumn → block reference
        lc_info: Dict[str, tuple] = {}
        for lc in _find_all_by_local(root, 'localColumn'):
            lc_id = lc.get('id', '').strip()
            if lc_id:
                vtype = (_child_text(lc, 'values_type', '') or
                         _child_text(lc, 'value_type', ''))
                values_el = _child_el(lc, 'values')
                block_ref = (values_el.get('ref_id', '').strip()
                             if values_el is not None else '')
                lc_info[lc_id] = (block_ref, vtype)

        # ----------------------------------------------------------------
        # channel groups → channels
        groups_found: Dict[str, List[str]] = {}

        for cg in _find_all_by_local(root, 'channelGroup'):
            gname = _child_text(cg, 'name', 'Group') or 'Group'
            groups_found.setdefault(gname, [])

            for ch in _find_all_by_local(cg, 'channel'):
                cname = _child_text(ch, 'name', 'Channel') or 'Channel'
                unit  = _child_text(ch, 'unit_string', '') or _child_text(ch, 'unit', '')

                values_el = _child_el(ch, 'values')
                if values_el is None:
                    continue

                lc_ref = values_el.get('ref_id', '').strip()
                if not lc_ref or lc_ref not in lc_info:
                    continue

                block_ref, vtype = lc_info[lc_ref]
                n_rows = lc_rows.get(lc_ref, 0)

                if not block_ref or block_ref not in block_info:
                    continue

                offset, length, btype, border = block_info[block_ref]
                resolved = vtype or btype or 'eFloat64Usi'
                dtype = _DTYPE_MAP.get(resolved, np.float64)

                if n_rows == 0 and length > 0 and dtype != np.object_:
                    n_rows = length // np.dtype(dtype).itemsize

                self._channels[cname] = {
                    'group':      gname,
                    'dtype':      dtype,
                    'offset':     offset,
                    'count':      n_rows,
                    'unit':       unit,
                    'byte_order': border,
                }
                groups_found[gname].append(cname)

        self._groups = groups_found

        # ----------------------------------------------------------------
        # If no channels found via channelGroup, try flat <channel> elements
        if not self._channels:
            logger.warning(
                "[TDM] No channels via channelGroup — trying flat scan"
            )
            self._parse_flat(root, id_map, lc_info, lc_rows, block_info)

        # ----------------------------------------------------------------
        # Last resort: old TDM format where <block> elements ARE the channels
        if not self._channels and block_info:
            logger.warning(
                "[TDM] No channels via flat scan — trying block-as-channel mode"
            )
            self._parse_from_blocks(root, block_info)

        # ----------------------------------------------------------------
        # Prefix channel names with group name when multiple groups exist
        if len(self._groups) > 1:
            new_ch: Dict[str, dict] = {}
            new_gr: Dict[str, List[str]] = {}
            for gname, ch_list in self._groups.items():
                new_gr[gname] = []
                for cname in ch_list:
                    info = self._channels.pop(cname, None)
                    if info is None:
                        continue
                    uname = f"{gname}/{cname}"
                    new_ch[uname] = info
                    new_gr[gname].append(uname)
            self._channels = new_ch
            self._groups   = new_gr

        if not self._channels:
            # Log XML structure for debugging
            logger.error(
                "[TDM] Could not find any channels. Root tag: %s, "
                "Child tags: %s",
                root.tag,
                [_local(c.tag) for c in list(root)[:15]],
            )
            logger.error(
                "[TDM] All localColumn ids: %s | All block ids: %s",
                list(lc_info.keys())[:10],
                list(block_info.keys())[:10],
            )

        logger.info(
            "[TDM] %d channels from %d groups — TDX: %s",
            len(self._channels), len(self._groups),
            os.path.basename(self.tdx_path or ''),
        )

    def _parse_flat(self, root, id_map, lc_info, lc_rows, block_info):
        """Fallback: find <channel> elements anywhere in the tree."""
        gname = 'Group'
        self._groups.setdefault(gname, [])

        for ch in _find_all_by_local(root, 'channel'):
            cname = _child_text(ch, 'name', '') or ch.get('id', 'Channel')
            unit  = _child_text(ch, 'unit_string', '') or _child_text(ch, 'unit', '')

            values_el = _child_el(ch, 'values')
            if values_el is None:
                continue

            lc_ref = values_el.get('ref_id', '').strip()
            if not lc_ref or lc_ref not in lc_info:
                continue

            block_ref, vtype = lc_info[lc_ref]
            n_rows = lc_rows.get(lc_ref, 0)

            if not block_ref or block_ref not in block_info:
                continue

            offset, length, btype, border = block_info[block_ref]
            resolved = vtype or btype or 'eFloat64Usi'
            dtype = _DTYPE_MAP.get(resolved, np.float64)

            if n_rows == 0 and length > 0 and dtype != np.object_:
                n_rows = length // np.dtype(dtype).itemsize

            self._channels[cname] = {
                'group':      gname,
                'dtype':      dtype,
                'offset':     offset,
                'count':      n_rows,
                'unit':       unit,
                'byte_order': border,
            }
            self._groups[gname].append(cname)

    def _parse_from_blocks(self, root: ET.Element, block_info: Dict[str, tuple]):
        """Old TDM format: <block> elements carry both binary descriptor and channel name."""
        gname = 'Group'
        self._groups.setdefault(gname, [])

        for blk in list(_find_all_by_local(root, 'block')) + list(_find_all_by_local(root, 'block_bdf')):
            bid = blk.get('id', '').strip()
            if not bid or bid not in block_info:
                continue

            cname = _child_text(blk, 'name', '') or bid
            unit  = _child_text(blk, 'unit_string', '') or _child_text(blk, 'unit', '')

            offset, length, btype, border = block_info[bid]
            dtype = _DTYPE_MAP.get(btype, np.float64)

            if length == 0:
                continue
            n_rows = length // np.dtype(dtype).itemsize
            if n_rows == 0:
                continue

            self._channels[cname] = {
                'group':      gname,
                'dtype':      dtype,
                'offset':     offset,
                'count':      n_rows,
                'unit':       unit,
                'byte_order': border,
            }
            self._groups[gname].append(cname)

    # ------------------------------------------------------------------
    def get_channel_names(self) -> List[str]:
        return list(self._channels.keys())

    def get_group_names(self) -> List[str]:
        return list(self._groups.keys())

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
        """Read *count* samples from *start* index for channel *name* (float64)."""
        if name not in self._channels:
            raise KeyError(
                f"Channel '{name}' not found. "
                f"Available: {list(self._channels.keys())}"
            )

        info  = self._channels[name]
        total = info['count']
        if count is None:
            count = max(0, total - start)
        count = min(count, max(0, total - start))
        if count <= 0:
            return np.array([], dtype=np.float64)

        kind = info.get('kind')
        if kind is None:
            return self._read_legacy(info, start, count)
        if kind == 'linear':
            first, step = info['linear']
            return first + step * np.arange(start, start + count, dtype=np.float64)

        raw = self._stored_values(info, start, count)
        if info.get('is_time'):
            values = (raw['sec'].astype(np.float64) + _LABVIEW_TO_UNIX_SECONDS
                      + raw['frac'].astype(np.float64) * 2.0 ** -64)
        else:
            values = raw.astype(np.float64)
        if kind == 'scaled':
            offset, slope = info['scale']
            values = offset + slope * values

        if 'flags' in info:
            f_offset, f_dtype = info['flags']
            with open(self.tdx_path, 'rb') as fh:
                fh.seek(f_offset + start * f_dtype.itemsize)
                flags = np.frombuffer(fh.read(len(values) * f_dtype.itemsize), dtype=f_dtype)
            if len(flags) == len(values):
                values = np.where(flags == 0, np.nan, values)
        return values

    def _read_legacy(self, info: dict, start: int, count: int) -> np.ndarray:
        """Channels found by the fallback parser: byte offsets, typed values."""
        dtype  = info['dtype']
        offset = info['offset']
        border = info['byte_order']

        itemsize    = np.dtype(dtype).itemsize
        byte_offset = offset + start * itemsize
        order       = '<' if border == 'littleEndian' else '>'
        dt          = np.dtype(dtype).newbyteorder(order)

        with open(self.tdx_path, 'rb') as fh:
            fh.seek(byte_offset)
            raw = fh.read(count * itemsize)

        arr = np.frombuffer(raw, dtype=dt)
        return arr.astype(np.float64, copy=False)

    def to_dict(self, max_rows: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Return all channels as {name: ndarray}."""
        result: Dict[str, np.ndarray] = {}
        for name in self._channels:
            try:
                result[name] = self.read_channel(name, count=max_rows)
            except Exception as exc:
                logger.warning("[TDM] Skipping channel '%s': %s", name, exc)
        return result

    def close(self):
        """Nothing stays open between reads."""
