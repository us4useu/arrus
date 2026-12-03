"""
This example shows how to use the arrus.Session.set_subsequences method, i.e.
how to change the range of TX/RXs to execute for each TX/RX sequence
of the already uploaded scheme (without uploading the scheme again).

The example runs the following stages (close the display window to move to
the next stage):

1. both sequences are run in full range,
2. both sequences are limited to some sub-sequences (narrowed images),
3. only Sequence:0 is enabled, Sequence:1 is disabled,
4. only Sequence:1 is enabled, Sequence:0 is disabled.
"""
import arrus
import arrus.session
import arrus.utils.imaging
import arrus.utils.us4r
import numpy as np
import arrus.ops.tgc
import arrus.medium
import time
import scipy.signal
import arrus.ops.us4r

from arrus.ops.us4r import (
    Scheme,
    Pulse,
    DataBufferSpec
)
from arrus.ops.imaging import LinSequence
from arrus.utils.imaging import *
from arrus.utils.gui import (
    Display2D, View2D, Layer2D
)

arrus.set_clog_level(arrus.logging.INFO)
arrus.add_log_file("test.log", arrus.logging.INFO)


def main():
    # Here starts communication with the device.
    medium = arrus.medium.Medium(name="water", speed_of_sound=2750)
    with arrus.Session("us4r.prototxt", medium=medium) as sess:
        us4r = sess.get_device("/Us4R:0")
        us4r.set_hv_voltage(20)
        us4r.set_hpf_corner_frequency(4_520_000)
        x_grid = np.arange(-25e-3, 25e-3, 0.1e-3)
        z_grid = np.arange(0, 40e-3, 0.1e-3)

        tx_frequency = 6e6

        # Two TX/RX sequences, 64 TX/RXs each. Sequence:0 scans with the left
        # half of the probe, Sequence:1 with the right half of the probe.
        sequence0 = LinSequence(
            tx_aperture_center_element=np.arange(0, 64),
            tx_aperture_size=64,
            tx_focus=10e-3,
            pulse=Pulse(center_frequency=tx_frequency, n_periods=2, inverse=False),
            rx_aperture_center_element=np.arange(0, 64),
            rx_aperture_size=64,
            rx_sample_range=(0, 1024),
            pri=120e-6,
            downsampling_factor=1,
            speed_of_sound=1450,
            sri=200e-3,
            name="Sequence:0"
        )
        sequence1 = LinSequence(
            tx_aperture_center_element=np.arange(64, 128),
            tx_aperture_size=64,
            tx_focus=10e-3,
            pulse=Pulse(center_frequency=tx_frequency, n_periods=2, inverse=False),
            rx_aperture_center_element=np.arange(64, 128),
            rx_aperture_size=64,
            rx_sample_range=(0, 1024),
            pri=120e-6,
            downsampling_factor=1,
            speed_of_sound=1450,
            sri=200e-3,
            name="Sequence:1"
        )
        sequences = (sequence0, sequence1)
        n_tx_rxs = [len(s.tx_aperture_center_element) for s in sequences]

        decimation_factor = 4

        if np.modf(decimation_factor)[0] == 0.25 or np.modf(decimation_factor)[0] == 0.75:
            filter_order = np.uint32(decimation_factor*64)
        elif np.modf(decimation_factor)[0] == 0.5:
            filter_order = np.uint32(decimation_factor*32)
        else:
            filter_order = np.uint32(decimation_factor*16)

        cutoff = tx_frequency
        fs = us4r.sampling_frequency
        coeffs = scipy.signal.firwin(filter_order, cutoff, fs=fs)
        coeffs = coeffs[filter_order//2:]
        digital_down_conversion = arrus.ops.us4r.DigitalDownConversion(
            demodulation_frequency=tx_frequency,
            decimation_factor=decimation_factor,
            fir_coefficients=coeffs)

        def get_processing(enabled_sequences):
            """
            Returns a processing graph with a single B-mode pipeline for each
            of the given (enabled) sequences.

            The i-th enabled sequence will be available in the i-th output
            of the graph. The sequences that are turned off do not produce
            any data, so they must not be connected to any pipeline.
            """
            pipelines = set()
            dependencies = {}
            for i, sequence in enumerate(enabled_sequences):
                pipeline = Pipeline(
                    steps=(
                        RemapToLogicalOrderV2(),
                        ToRealOrComplex(),
                        RxBeamforming(),
                        EnvelopeDetection(),
                        Transpose(axes=(0, 2, 1)),
                        ScanConversion(x_grid, z_grid),
                        Mean(axis=0),
                        LogCompression(),
                    ),
                    name=f"Pipeline{i}",
                    placement="/GPU:0"
                )
                pipelines.add(pipeline)
                # The input of the pipeline is the sequence with the given name.
                dependencies[pipeline.name] = sequence.name
                dependencies[f"Output:{i}"] = f"{pipeline.name}/Output:0"
            return Graph(operations=pipelines, dependencies=dependencies)

        def show(title, buffer, metadata):
            """
            Runs the currently set (sub-)sequences and displays the output
            images, until the window is closed.

            :param metadata: the list of the processing output metadata (one
              for each output of the processing graph)
            """
            display = Display2D(
                title=title,
                views=[
                    View2D(layers=[
                        Layer2D(metadata=m, value_range=(0, 80), cmap="gray", input=i)
                    ])
                    for i, m in enumerate(metadata)
                ],
                input_timeout=20,
            )
            sess.start_scheme()
            # The below function blocks current thread until the window is closed.
            display.start(buffer)
            # NOTE: the scheme must be stopped before calling set_subsequences.
            sess.stop_scheme()

        # Declare the complete scheme to execute on the devices.
        scheme = Scheme(
            # Run the provided sequences.
            tx_rx_sequence=sequences,
            # Processing graph to perform on the GPU device.
            processing=get_processing(sequences),
            rx_buffer_size=11,
            output_buffer=DataBufferSpec(type="FIFO", n_elements=11),
            digital_down_conversion=digital_down_conversion,
            work_mode="SYNC",
        )

        # 1. Upload the scheme on the us4r-lite device and run both sequences
        # in the full range.
        buffer, metadata = sess.upload(scheme)
        us4r.set_tgc(arrus.ops.tgc.LinearTgc(start=14, slope=2e2))
        show("Full sequences", buffer, metadata)

        # 2. Limit each sequence to some sub-sequence.
        # slices[i] is the [start, end) range of TX/RXs to run for the i-th
        # sequence of the Scheme.tx_rx_sequence (the `end` TX/RX is excluded).
        # Here we select 32 TX/RXs from the middle of each sequence, so the
        # images should become two times narrower.
        slices = (slice(16, 48), slice(16, 48))
        start = time.time()
        # NOTE: set_subsequences returns a new buffer and metadata, the ones
        # returned by sess.upload are no longer valid. Also, a new processing
        # graph is required, as the size of the input data changes.
        # Optionally, a new SRI can be set for each of the sequences.
        buffer, metadata = sess.set_subsequences(
            slices=slices,
            sris=(25e-3, 25e-3),
            processing=get_processing(sequences)
        )
        print(f"Time for set_subsequences: {time.time()-start} s")
        show(f"Sub-sequences: {slices}", buffer, metadata)

        # 3. Enable Sequence:0, disable Sequence:1.
        # To turn off the sequence, set an empty range (start equal to end)
        # for that sequence. Here Sequence:0 is run in the full range again.
        # The processing graph should use the enabled sequence only.
        # None means that no SRI is set for the given sequence.
        # NOTE: when the processing graph has only one output, a single
        # metadata object is returned (instead of the list of metadata).
        buffer, metadata = sess.set_subsequences(
            slices=(slice(0, n_tx_rxs[0]), slice(0, 0)),
            sris=(50e-3, None),
            processing=get_processing([sequence0])
        )
        show("Sequence:0 enabled, Sequence:1 disabled", buffer, [metadata])

        # 4. Enable Sequence:1, disable Sequence:0.
        buffer, metadata = sess.set_subsequences(
            slices=(slice(0, 0), slice(0, n_tx_rxs[1])),
            sris=(None, 50e-3),
            processing=get_processing([sequence1])
        )
        show("Sequence:0 disabled, Sequence:1 enabled", buffer, [metadata])

    # When we exit the above scope, the session and scheme is properly closed.
    print("Stopping the example.")


if __name__ == "__main__":
    main()
