#ifndef ARRUS_CORE_DEVICES_US4R_US4OEM_US4OEMIMPLBASE_H
#define ARRUS_CORE_DEVICES_US4R_US4OEM_US4OEMIMPLBASE_H

#include <functional>
#include <mutex>
#include <vector>
#include <utility>
#include "arrus/core/devices/us4r/external/ius4oem/IUs4OEMFactory.h"
#include "arrus/core/api/devices/us4r/RxSettings.h"
#include "arrus/core/api/devices/us4r/FrameChannelMapping.h"
#include "arrus/core/api/devices/us4r/Us4OEM.h"
#include "arrus/core/devices/TxRxParameters.h"
#include "arrus/core/api/ops/us4r/tgc.h"
#include "arrus/core/devices/UltrasoundDevice.h"
#include "Us4OEMUploadResult.h"
#include "arrus/core/devices/us4r/TxWaveformConverter.h"

namespace arrus::devices {

class Us4OEMImplBase : public Us4OEM, public UltrasoundDevice {
public:
    using Handle = std::unique_ptr<Us4OEMImplBase>;
    using RawHandle = PtrHandle<Us4OEMImplBase>;

    ~Us4OEMImplBase() override = default;

    Us4OEMImplBase(Us4OEMImplBase const &) = delete;

    Us4OEMImplBase(Us4OEMImplBase const &&) = delete;

    void operator=(Us4OEMImplBase const &) = delete;

    void operator=(Us4OEMImplBase const &&) = delete;

    void syncTrigger() override = 0;

    virtual bool isMaster() = 0;

    /**
     * Uploads the given Scheme on this OEM.
     *
     * @param txDelays sequence ordinal number -> profile ordinal number -> TX delays array (nfirings, n channels)
     */
    virtual Us4OEMUploadResult upload(const std::vector<us4r::TxRxParametersSequence> &sequences, uint16 rxBufferSize,
                                      ops::us4r::Scheme::WorkMode workMode,
                                      const std::optional<ops::us4r::DigitalDownConversion> &ddc,
                                      const std::vector<std::vector<arrus::framework::NdArray>> &txDelays,
                                      const std::vector<TxTimeout> &txTimeouts = {}) = 0;

    virtual Ius4OEMRawHandle getIUs4OEM() = 0;

    virtual TxWaveformConverter getTxWaveformConverter() = 0;
    virtual void enableSequencer(uint16 startEntry, bool dvddMask) = 0;
    virtual std::vector<uint8_t> getChannelMapping() = 0;
    virtual void setRxSettings(const RxSettings& settings) = 0;
    virtual void setTestPattern(RxTestPattern pattern) = 0;
    virtual BitstreamId addIOBitstream(const std::vector<uint8_t> &levels, const std::vector<uint16_t> &periods) = 0;
    virtual void setIOBitstream(BitstreamId id, const std::vector<uint8_t> &levels, const std::vector<uint16_t> &periods) = 0;
    virtual Us4OEMDescriptor getDescriptor() const = 0;


    /**
     * Sets maximum pulse length that can be set during the TX/RX sequence programming.
     * std::nullopt means to use up to 32 TX cycles.
     *
     * @param maxLength maximum pulse length (s) nullopt means to use the default 32 TX cycles (legacy OEM constraint)
     */
    virtual void setMaximumPulseLength(std::optional<float> maxLength) = 0;

    /**
     * The Us4R context required to validate the us4OEM IO access methods.
     */
    struct IoAccessContext {
        /** The number of us4OEMs in the system. */
        size_t nUs4OEMs{0};
        /** Whether the probe adapter has any IO capability (e.g. probe connected check). */
        bool hasAdapterIOCapabilities{false};
        /** Whether any IO bitstreams are in use. */
        bool hasIOBitstreams{false};
        /** True if the system is currently stopped. */
        std::function<bool()> isStopped;
        /** Locks the system state (the lock should be kept until the IO operation completes). */
        std::function<std::unique_lock<std::recursive_mutex>()> lockState;
    };

    /**
     * Sets the context used for IO access methods validation. Should be called by the Us4R.
     */
    virtual void setIoAccessContext(IoAccessContext context) = 0;


    virtual void sync(std::optional<long long> timeout) = 0;

    /**
     * Configures the system to sync with the HVPS Measurement done irq.
     * This method is intended to be used in the probe_check implementation.
     */
    virtual void setWaitForHVPSMeasurementDone() override = 0;
    /**
     * Waits for the HVPS Measurement done irq.
     * This method is intended to be used in the probe_check implementation.
     */
    virtual void waitForHVPSMeasurementDone(std::optional<long long> timeout) override = 0;


    HVPSMeasurement getHVPSMeasurement(bool compensated = true) override = 0;

    HVPSScalarMeasurement getHVPSScalarMeasurement() override = 0;

    float setHVPSSyncMeasurement(uint16_t nSamples, float frequency) override = 0;

    virtual void clearDMACallbacks() = 0;

    virtual std::pair<float, float> getTGCValueRange() const = 0;
    virtual bool isAFEJD18() = 0;
    virtual bool isAFEJD48() = 0;

    /** Sets the TX delay profiles to the given sequences */
    virtual void setTxDelaysProfiles(const std::vector<std::pair<size_t, size_t>> &profiles) = 0;

    virtual int64_t getHVPSTuningInfo() = 0;

protected:
    explicit Us4OEMImplBase(const DeviceId &id) : Us4OEM(id) {}
};

}

#endif //ARRUS_CORE_DEVICES_US4R_US4OEM_US4OEMIMPLBASE_H
