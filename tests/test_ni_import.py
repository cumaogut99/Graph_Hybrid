"""
NI TDM/TDX and TDMS import: readers, conversion to MPAI and the loader.

TDM files are real DIAdem/LabVIEW files (tests/data/ni, see README there);
TDMS files are written with nptdms.
"""

import datetime
import os
import shutil

import numpy as np
import pytest

from src.data.ni_to_mpai_converter import NiToMpaiConverter, ni_preview_frame, open_ni_reader
from src.data.tdm_reader import TdmReader

NI_DATA = os.path.join(os.path.dirname(__file__), 'data', 'ni')
ZIP_TDM = os.path.join(NI_DATA, '2021-02-26_07-55-01.tdm')
TIME_TDM = os.path.join(NI_DATA, 'test_file_time.tdm')
SAMPLE_TDM = os.path.join(NI_DATA, 'test_sample0001.tdm')


def _utc(seconds):
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc)


def _convert(source, tmp_path, **settings):
    out = str(tmp_path / (os.path.basename(source) + '.mpai'))
    converter = NiToMpaiConverter(str(source), out, settings)
    errors = []
    converter.error.connect(errors.append)
    assert converter.convert(), errors
    from src.data.data_reader import MpaiDirectoryReader
    reader = MpaiDirectoryReader(out)
    rows = reader.get_row_count()
    columns = {c: np.asarray(reader.load_column_slice(c, 0, rows)) for c in reader.get_column_names()}
    return converter, columns


# --- TDM reader on real files -------------------------------------------------

# n, sum, values at 0 / 1000 / last; from tdm_loader's reference text files
ZIP_EXPECTED = {
    'Rohwerte_[200Hz]/Zeit_[200Hz]-rel': (11316, 320101.3499984741, (0.0, 5.0, 56.57499694824219)),
    'Rohwerte_[200Hz]/Zeit_[200Hz]-abs': (11316, 721750989250550.4, (63781458901.595, 63781458906.595, 63781458958.17)),
    'Rohwerte_[200Hz]/F___Zylinder_02': (11314, -163714380.0, (384.9, 428.1, -214.2)),
    'Auswertung/eps_HAC_RE_CIT_UN_c_Offset': (11316, 22774.15964611525, (0.22361906490743877, 0.22361906490743877, 3.6463598543202806)),
}


@pytest.mark.parametrize('name', list(ZIP_EXPECTED))
def test_tdm_zip_file_explicit_implicit_and_raw_linear_channels(name):
    reader = TdmReader(ZIP_TDM)
    n, total, (first, at_1000, last) = ZIP_EXPECTED[name]
    values = reader.read_channel(name)
    assert len(values) == n
    assert values.sum() == pytest.approx(total, rel=1e-12)
    assert (values[0], values[1000], values[-1]) == pytest.approx((first, at_1000, last), rel=1e-12)
    # chunked reads (the converter reads in chunks) give the same values
    np.testing.assert_array_equal(reader.read_channel(name, 1000, 50), values[1000:1050])


def test_tdm_groups_units_and_integer_channels():
    reader = TdmReader(SAMPLE_TDM)
    assert reader.get_group_names() == ['channel2_test123$$?', 'channel2']
    assert reader.get_channel_unit('channel2_test123$$?/Float as Float') == 'eV'
    np.testing.assert_array_equal(
        reader.read_channel('channel2_test123$$?/Integer32_with_max_min'),
        [9, 10, 11, -50, 2147483647, -2147483648])
    # unnamed channels get unique names
    assert 'channel2/Channel 1' in reader.get_channel_names()


def test_tdm_timestamp_channel_is_epoch_seconds():
    reader = TdmReader(TIME_TDM)
    assert reader.is_absolute_time('Time')
    t = reader.read_channel('Time')
    assert _utc(t[0]).isoformat().startswith('2022-11-04T14:37:48.5653')
    assert _utc(t[-1]).isoformat().startswith('2022-11-04T14:38:05.7653')
    assert reader.get_waveform_timing('Untitled 1') == (0.0, 1.0)


def test_tdx_path_is_accepted_too(tmp_path):
    assert TdmReader(TIME_TDM.replace('.tdm', '.tdx')).get_channel_names() == TdmReader(TIME_TDM).get_channel_names()


# --- conversion -----------------------------------------------------------------

def test_tdm_conversion_uses_the_time_channel(tmp_path):
    converter, cols = _convert(ZIP_TDM, tmp_path)
    time_col = 'Rohwerte_[200Hz]/Zeit_[200Hz]-rel'
    assert list(cols)[0] == time_col
    assert len(cols[time_col]) == 11316
    assert cols[time_col][1000] == pytest.approx(5.0)
    # a channel two samples shorter is padded with its last value
    zyl = cols['Rohwerte_[200Hz]/F___Zylinder_02']
    assert zyl[1000] == pytest.approx(428.1) and zyl[-1] == pytest.approx(-214.2)
    assert not converter.time_is_datetime


def test_tdm_timestamp_time_column_enables_datetime_axis(tmp_path):
    converter, cols = _convert(TIME_TDM, tmp_path)
    assert converter.time_is_datetime
    assert _utc(cols['Time'][0]).year == 2022
    assert cols['Untitled 1'][0] == pytest.approx(27.01)


@pytest.fixture(scope='module')
def tdms_files(tmp_path_factory):
    from nptdms import ChannelObject, TdmsWriter
    d = tmp_path_factory.mktemp('tdms')
    t = np.arange(1000) * 0.01
    files = {}
    files['explicit'] = d / 'explicit.tdms'
    with TdmsWriter(str(files['explicit'])) as w:
        w.write_segment([ChannelObject('Data', 'Time', t), ChannelObject('Data', 'RPM', 2000 + t)])
    files['waveform'] = d / 'waveform.tdms'
    wf = {'wf_increment': 0.002, 'wf_start_offset': 0.5, 'unit_string': 'rpm'}
    with TdmsWriter(str(files['waveform'])) as w:
        w.write_segment([ChannelObject('Daq', 'RPM', 2000 + t, properties=wf),
                         ChannelObject('Daq', 'EGT1', 600 + t, properties=wf)])
    files['groups'] = d / 'groups.tdms'
    with TdmsWriter(str(files['groups'])) as w:
        w.write_segment([ChannelObject('Fast', 'Time', t), ChannelObject('Fast', 'P', np.sin(t)),
                         ChannelObject('Slow', 'Time', t[::10]), ChannelObject('Slow', 'T', 100 + t[::10] * 2)])
    files['types'] = d / 'types.tdms'
    stamps = np.datetime64('2024-01-15T14:30:00') + (np.arange(1000) * 10).astype('timedelta64[ms]')
    with TdmsWriter(str(files['types'])) as w:
        w.write_segment([ChannelObject('G', 'Timestamp', stamps), ChannelObject('G', 'Value', t * 2),
                         ChannelObject('G', 'Label', np.array(['a'] * 1000))])
    return files


def test_tdms_values_are_read(tdms_files, tmp_path):
    _, cols = _convert(tdms_files['explicit'], tmp_path)
    np.testing.assert_allclose(cols['Data/Time'], np.arange(1000) * 0.01)
    np.testing.assert_allclose(cols['Data/RPM'], 2000 + np.arange(1000) * 0.01)


def test_tdms_waveform_timing_builds_the_time_column(tdms_files, tmp_path):
    _, cols = _convert(tdms_files['waveform'], tmp_path)
    assert list(cols)[0] == 'time'
    np.testing.assert_allclose(cols['time'][:3], [0.5, 0.502, 0.504])
    assert cols['Daq/EGT1'][-1] == pytest.approx(609.99)


def test_tdms_slower_group_is_interpolated_onto_the_time_base(tdms_files, tmp_path):
    _, cols = _convert(tdms_files['groups'], tmp_path)
    assert len(cols['Slow/T']) == 1000
    # T = 100 + 2 t, sampled every 0.1 s; interpolated at t = 0.05 and 5.03
    assert cols['Slow/T'][5] == pytest.approx(100.1)
    assert cols['Slow/T'][503] == pytest.approx(110.06)


def test_tdms_timestamps_and_text_channels(tdms_files, tmp_path):
    converter, cols = _convert(tdms_files['types'], tmp_path)
    assert converter.time_is_datetime
    assert 'G/Label' not in cols
    assert _utc(cols['G/Timestamp'][1]).isoformat() == '2024-01-15T14:30:00.010000+00:00'


def test_new_time_column_from_the_import_dialog(tdms_files, tmp_path):
    _, cols = _convert(tdms_files['waveform'], tmp_path, create_custom_time=True,
                       sampling_frequency=100.0, new_time_column_name='t_new')
    np.testing.assert_allclose(cols['t_new'][:3], [0.0, 0.01, 0.02])


def test_preview_puts_the_time_column_first(tdms_files):
    reader = open_ni_reader(str(tdms_files['waveform']))
    try:
        frame = ni_preview_frame(reader, 100)
    finally:
        reader.close()
    assert frame.columns[0] == 'time'
    assert frame['time'][1] == pytest.approx(0.502)
    reader = open_ni_reader(str(tdms_files['groups']))
    try:
        frame = ni_preview_frame(reader, 100)  # channels of different lengths
    finally:
        reader.close()
    assert frame.columns[0] == 'Fast/Time' and frame.height == 100


# --- loader: settings from the import dialog, cache -----------------------------

def _load(qapp, path):
    from src.data.data_import_dialog import DataImportDialog
    from src.data.data_loader import DataLoader
    import time
    dialog = DataImportDialog(str(path))
    end = time.time() + 10
    while dialog.preview_df is None and time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    settings = dialog.get_import_settings()
    dialog.close()
    loader = DataLoader(settings)
    result = {}
    loader.finished.connect(lambda reader, col: result.update(reader=reader, col=col))
    loader.error.connect(lambda msg: result.update(error=msg))
    loader.run()
    assert 'error' not in result, result.get('error')
    return loader, result['reader'], result['col']


def test_loader_imports_tdm_with_datetime_axis_and_cache(qapp, tmp_path):
    src = tmp_path / 'test_file_time.tdm'
    for ext in ('.tdm', '.tdx'):
        shutil.copy(TIME_TDM.replace('.tdm', ext), str(src).replace('.tdm', ext))
    loader, reader, time_col = _load(qapp, src)
    assert time_col == 'Time' and loader._datetime_converted
    first = reader.load_column_slice('Untitled 1', 0, 3)
    assert first[0] == pytest.approx(27.01)
    # second load comes from the cache and keeps the datetime axis
    loader, reader, _ = _load(qapp, src)
    assert loader._datetime_converted
    assert reader.load_column_slice('Untitled 1', 0, 1)[0] == pytest.approx(27.01)


def test_loader_imports_tdms_waveform(qapp, tdms_files):
    loader, reader, time_col = _load(qapp, tdms_files['waveform'])
    assert time_col == 'time' and not loader._datetime_converted
    np.testing.assert_allclose(reader.load_column_slice('time', 0, 2), [0.5, 0.502])
    assert reader.load_column_slice('Daq/RPM', 0, 1)[0] == pytest.approx(2000.0)
