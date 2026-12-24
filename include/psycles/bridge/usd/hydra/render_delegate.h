#pragma once

#include <psycles/bridge/usd/import/space.h>

// Older external consumers may only define PSYCLES_HAS_OPENUSD.
#ifndef PSYCLES_HAS_HYDRA
#  if defined(PSYCLES_HAS_OPENUSD) && __has_include(<pxr/imaging/hd/renderDelegate.h>)
#    define PSYCLES_HAS_HYDRA 1
#  else
#    define PSYCLES_HAS_HYDRA 0
#  endif
#endif

#if PSYCLES_HAS_HYDRA
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/rendererPlugin.h>
#endif

namespace psycles::frontend_usd {

[[nodiscard]] constexpr bool openusd_hydra_enabled() noexcept {
#if PSYCLES_HAS_HYDRA
    return true;
#else
    return false;
#endif
}

#if PSYCLES_HAS_HYDRA
class HdPsyclesRenderDelegate final : public PXR_NS::HdRenderDelegate {
public:
    HdPsyclesRenderDelegate();
    explicit HdPsyclesRenderDelegate(const PXR_NS::HdRenderSettingsMap &settingsMap);
    ~HdPsyclesRenderDelegate() override;

    const PXR_NS::TfTokenVector &GetSupportedRprimTypes() const override;
    const PXR_NS::TfTokenVector &GetSupportedSprimTypes() const override;
    const PXR_NS::TfTokenVector &GetSupportedBprimTypes() const override;

    PXR_NS::HdResourceRegistrySharedPtr GetResourceRegistry() const override;
    PXR_NS::HdRenderPassSharedPtr CreateRenderPass(
        PXR_NS::HdRenderIndex *index,
        const PXR_NS::HdRprimCollection &collection) override;
    PXR_NS::HdInstancer *CreateInstancer(
        PXR_NS::HdSceneDelegate *delegate,
        const PXR_NS::SdfPath &id) override;
    void DestroyInstancer(PXR_NS::HdInstancer *instancer) override;
    PXR_NS::HdRprim *CreateRprim(
        const PXR_NS::TfToken &typeId,
        const PXR_NS::SdfPath &rprimId) override;
    void DestroyRprim(PXR_NS::HdRprim *rPrim) override;
    PXR_NS::HdSprim *CreateSprim(
        const PXR_NS::TfToken &typeId,
        const PXR_NS::SdfPath &sprimId) override;
    PXR_NS::HdSprim *CreateFallbackSprim(const PXR_NS::TfToken &typeId) override;
    void DestroySprim(PXR_NS::HdSprim *sPrim) override;
    PXR_NS::HdBprim *CreateBprim(
        const PXR_NS::TfToken &typeId,
        const PXR_NS::SdfPath &bprimId) override;
    PXR_NS::HdBprim *CreateFallbackBprim(const PXR_NS::TfToken &typeId) override;
    void DestroyBprim(PXR_NS::HdBprim *bPrim) override;
    void CommitResources(PXR_NS::HdChangeTracker *tracker) override;
    PXR_NS::HdRenderParam *GetRenderParam() const override;
};
#endif

}// namespace psycles::frontend_usd
