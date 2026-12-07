"""
This script acquires and reconstructs RF img for plane wave imaging.
GPU is required.
"""
import time
import numpy as np
import arrus
import scipy.signal
import arrus.ops.us4r
from arrus.ops.us4r import *
from arrus.ops.imaging import *
from arrus.utils.gui import Display2D
from arrus.utils.imaging import *
from collections import deque

arrus.set_clog_level(arrus.logging.INFO)
arrus.add_log_file("test.log", arrus.logging.INFO)


def main_menu(session):
    global current_frame
    # Focus depth [mm] -> TX delay profile number (the order of tx_focuses).
    depth_to_profile = {round(c.value*1e3): i for i, c in enumerate(tx_focuses)}
    depths = sorted(depth_to_profile)
    print("\nAvailable operations:")
    print(f"  f - change TX focus depth, available depths: {depths[0]}..{depths[-1]} mm")
    print("  q - quit this menu (close the display window to stop the script)")
    while True:
        c = input("\n[f] change TX focus, [q] quit menu: ")
        if c == "q":
            print("Bye bye")
            return
        elif c == "f":
            v = input(f"TX focus depth [mm] ({depths[0]}..{depths[-1]}): ")
            try:
                profile = depth_to_profile[int(v)]
            except (ValueError, KeyError):
                print(f"Invalid focus depth: {v}, available depths [mm]: {depths}")
                continue
            start = time.time()
            session.set_parameters({
                "/Us4R:0/TxRxSequence:0/txFocus": profile
            })
            end = time.time()
            print(f"This took: {end-start}")
        else:
            print(f"unknown operation: {c}")



# Here starts communication with the device.
with arrus.Session("us4r.prototxt") as sess:
    us4r = sess.get_device("/Us4R:0")
    us4r.set_hv_voltage(20)

    # TX focus profiles, uploaded to the device together with the scheme.
    #
    # Each Constant defines one TX focus depth: 5, 6, ..., 29 mm (25 profiles in total).
    # - value: the focus depth [m],
    # - placement: the device that stores the profile,
    # - name: /<sequence name>/txFocus:<suffix>; the sequence name must match the `name` of the sequence below.
    #
    # During upload, ARRUS computes the full set of TX delays (for every TX/RX of the sequence) for each
    # focus depth. The profiles are numbered 0, 1, 2, ... in the order of this list, so profile 0 is 5 mm,
    # profile 15 is 20 mm and profile 24 is 29 mm.
    #
    # At runtime, session.set_parameters({"/Us4R:0/TxRxSequence:0/txFocus": <profile number>}) switches
    # between these pre-computed profiles; the value is the profile number, not the focus depth.
    tx_focuses = [
        arrus.Constant(value=i*1e-3, placement="/Us4R:0", name=f"/TxRxSequence:0/txFocus:{i}")
            for i in range(5, 30)
    ]

    sequence = LinSequence(
        tx_aperture_center_element=np.arange(0, 192),
        tx_aperture_size=64,
        tx_focus=20e-3,
        pulse=Pulse(center_frequency=8e6, n_periods=2, inverse=False),
        rx_aperture_center_element=np.arange(0, 192),
        rx_aperture_size=64,
        rx_sample_range=(0, 2*640),
        pri=200e-6,
        tgc_start=14,
        tgc_slope=2e2,
        speed_of_sound=1450,
        name="TxRxSequence:0"
    )

    # Imaging output grid.
    x_grid = np.arange(-35, 35, 0.1) * 1e-3
    z_grid = np.arange(5, 40, 0.1) * 1e-3

    decimation_factor = 4

    if np.modf(decimation_factor)[0] == 0.25 or np.modf(decimation_factor)[0] == 0.75 :
        filter_order = np.uint32(decimation_factor*64)
    elif np.modf(decimation_factor)[0] == 0.5 :
        filter_order = np.uint32(decimation_factor*32)
    else :
        filter_order = np.uint32(decimation_factor*16)

    cutoff = 8e6
    fs = us4r.sampling_frequency
    coeffs = scipy.signal.firwin(filter_order, cutoff, fs=fs)
    coeffs = coeffs[filter_order//2:]

    q = deque(maxlen=10)
    scheme = Scheme(
        tx_rx_sequence=sequence,
        processing=Pipeline(
            steps=(
                RemapToLogicalOrderV2(),
                # Save the data to q.
                ToRealOrComplex(),
                RxBeamforming(),
                EnvelopeDetection(),
                Transpose(axes=(0, 2, 1)),
                ScanConversion(x_grid, z_grid),
                Mean(axis=0),
                LogCompression()
            ),
            placement="/GPU:0"),
        digital_down_conversion=arrus.ops.us4r.DigitalDownConversion(
           demodulation_frequency=8e6,
           decimation_factor=decimation_factor,
           fir_coefficients=coeffs),
        # The TX focus profiles defined above: computed and uploaded to the device in sess.upload(scheme),
        # then selectable at runtime with session.set_parameters (see main_menu).
        constants=tx_focuses
    )
    # Upload sequence on the us4r-lite device.
    buffer, metadata = sess.upload(scheme)
    display = Display2D(metadata=metadata, value_range=(0, 100),
                        show_colorbar=True, cmap="gray",
                        # (ox_min, ox_max, oz_max, oz_min), in mm
                        extent=(x_grid[0]*1e3, x_grid[-1]*1e3, z_grid[-1]*1e3, z_grid[0]*1e3),
                        xlabel="OX [mm]", ylabel="OZ [mm]")

    # Daemon thread: it does not keep the script alive, so the menu (blocked in input())
    # ends together with the script when the display window is closed.
    t = threading.Thread(target=main_menu, args=(sess, ), daemon=True)
    t.start()

    sess.start_scheme()
    display.start(buffer)

# When we exit the above scope, the session and scheme is properly closed.
print("Stopping the example.")
