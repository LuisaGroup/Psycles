#include <psycles/bridge/usd/hydra/render_delegate.h>

#if defined(PSYCLES_HAS_OPENUSD)

#include <psycles/compiler/graph/direct_material_builder.h>
#include <psycles/compiler/graph/usd_material_frontend.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/render/schedule/renderer.h>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/mesh.h>
#include <pxr/imaging/hd/renderBuffer.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/rprimCollection.h>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

const TfTokenVector k_supported_rprims{HdPrimTypeTokens->mesh,
                                     HdPrimTypeTokens->basisCurves};
const TfTokenVector k_supported_sprims{
    HdPrimTypeTokens->camera,
    HdPrimTypeTokens->material,
    HdPrimTypeTokens->domeLight,
    HdPrimTypeTokens->rectLight,
    HdPrimTypeTokens->diskLight,
    HdPrimTypeTokens->sphereLight,
    HdPrimTypeTokens->distantLight};
const TfTokenVector k_supported_bprims{HdPrimTypeTokens->renderBuffer};

class HdPsyclesRenderPass final : public HdRenderPass {
public:
    HdPsyclesRenderPass(
        HdRenderIndex *index,
        const HdRprimCollection &collection,
        psycles::contract::SceneDatabase *db)
        : HdRenderPass{index, collection}, _database{db} {}

    ~HdPsyclesRenderPass() override = default;

protected:
    void _Execute(
        const HdRenderPassStateSharedPtr &renderPassState,
        const TfTokenVector &renderTags) override {
        (void)renderPassState;
        (void)renderTags;
        if (_database == nullptr) {
            return;
        }
    }

private:
    psycles::contract::SceneDatabase *_database{nullptr};
};

class HdPsyclesMesh final : public HdMesh {
public:
    explicit HdPsyclesMesh(const SdfPath &id) : HdMesh{id} {}

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::Clean | HdChangeTracker::InitRepr |
               HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyTopology |
               HdChangeTracker::DirtyTransform |
               HdChangeTracker::DirtyMaterialId |
               HdChangeTracker::DirtyVisibility;
    }

    void Sync(
        HdSceneDelegate *sceneDelegate,
        HdRenderParam *renderParam,
        HdDirtyBits *dirtyBits,
        const TfToken &reprToken) override {
        (void)sceneDelegate;
        (void)renderParam;
        (void)reprToken;
        *dirtyBits &= ~HdChangeTracker::AllSceneDirtyBits;
    }

    void Finalize(HdRenderParam *renderParam) override { (void)renderParam; }

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override {
        return bits;
    }
    void _InitRepr(
        const TfToken &reprToken,
        HdDirtyBits *dirtyBits) override {
        (void)reprToken;
        (void)dirtyBits;
    }
};

class HdPsyclesCamera final : public HdCamera {
public:
    explicit HdPsyclesCamera(const SdfPath &id) : HdCamera{id} {}
};

class HdPsyclesMaterial final : public HdMaterial {
public:
    explicit HdPsyclesMaterial(const SdfPath &id) : HdMaterial{id} {}

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::Clean | HdChangeTracker::DirtyParams |
               HdChangeTracker::DirtyResource;
    }

    void Sync(
        HdSceneDelegate *sceneDelegate,
        HdRenderParam *renderParam,
        HdDirtyBits *dirtyBits) override {
        (void)sceneDelegate;
        (void)renderParam;
        *dirtyBits = HdChangeTracker::Clean;
    }
};

class HdPsyclesLight final : public HdLight {
public:
    HdPsyclesLight(const TfToken &typeId, const SdfPath &id)
        : HdLight{id}, _type_id{typeId} {}

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::AllDirty;
    }

    void Sync(
        HdSceneDelegate *sceneDelegate,
        HdRenderParam *renderParam,
        HdDirtyBits *dirtyBits) override {
        (void)sceneDelegate;
        (void)renderParam;
        (void)_type_id;
        *dirtyBits = HdChangeTracker::Clean;
    }

private:
    TfToken _type_id;
};

class HdPsyclesRenderBuffer final : public HdRenderBuffer {
public:
    explicit HdPsyclesRenderBuffer(const SdfPath &id)
        : HdRenderBuffer{id} {}

    bool Allocate(
        const GfVec3i &dimensions,
        HdFormat format,
        bool multiSampled) override {
        (void)multiSampled;
        _dims = dimensions;
        _format = format;
        const std::size_t px =
            static_cast<std::size_t>(std::max(dimensions[0], 0)) *
            static_cast<std::size_t>(std::max(dimensions[1], 0));
        _storage.assign(px * 4u, 0.0f);
        return true;
    }

    unsigned int GetWidth() const override {
        return static_cast<unsigned int>(_dims[0]);
    }
    unsigned int GetHeight() const override {
        return static_cast<unsigned int>(_dims[1]);
    }
    unsigned int GetDepth() const override {
        return static_cast<unsigned int>(_dims[2]);
    }
    HdFormat GetFormat() const override { return _format; }
    bool IsMultiSampled() const override { return false; }
    void *Map() override { return _storage.data(); }
    void Unmap() override {}
    bool IsMapped() const override { return false; }
    void Resolve() override {}
    bool IsConverged() const override { return true; }

protected:
    void _Deallocate() override { _storage.clear(); }

private:
    GfVec3i _dims{0, 0, 0};
    HdFormat _format{HdFormatFloat32Vec4};
    std::vector<float> _storage;
};

}// namespace

PXR_NAMESPACE_CLOSE_SCOPE

namespace psycles::frontend_usd {

HdPsyclesRenderDelegate::HdPsyclesRenderDelegate() = default;

HdPsyclesRenderDelegate::HdPsyclesRenderDelegate(
    const PXR_NS::HdRenderSettingsMap &settingsMap) {
    (void)settingsMap;
}

HdPsyclesRenderDelegate::~HdPsyclesRenderDelegate() = default;

const PXR_NS::TfTokenVector &
HdPsyclesRenderDelegate::GetSupportedRprimTypes() const {
    return PXR_NS::k_supported_rprims;
}

const PXR_NS::TfTokenVector &
HdPsyclesRenderDelegate::GetSupportedSprimTypes() const {
    return PXR_NS::k_supported_sprims;
}

const PXR_NS::TfTokenVector &
HdPsyclesRenderDelegate::GetSupportedBprimTypes() const {
    return PXR_NS::k_supported_bprims;
}

PXR_NS::HdResourceRegistrySharedPtr
HdPsyclesRenderDelegate::GetResourceRegistry() const {
    return std::make_shared<PXR_NS::HdResourceRegistry>();
}

PXR_NS::HdRenderPassSharedPtr HdPsyclesRenderDelegate::CreateRenderPass(
    PXR_NS::HdRenderIndex *index,
    const PXR_NS::HdRprimCollection &collection) {
    return std::make_shared<PXR_NS::HdPsyclesRenderPass>(
        index, collection, nullptr);
}

PXR_NS::HdInstancer *HdPsyclesRenderDelegate::CreateInstancer(
    PXR_NS::HdSceneDelegate *delegate,
    const PXR_NS::SdfPath &id) {
    return new PXR_NS::HdInstancer{delegate, id};
}

void HdPsyclesRenderDelegate::DestroyInstancer(PXR_NS::HdInstancer *instancer) {
    delete instancer;
}

PXR_NS::HdRprim *HdPsyclesRenderDelegate::CreateRprim(
    const PXR_NS::TfToken &typeId,
    const PXR_NS::SdfPath &rprimId) {
    if (typeId == PXR_NS::HdPrimTypeTokens->mesh) {
        return new PXR_NS::HdPsyclesMesh{rprimId};
    }
    return nullptr;
}

void HdPsyclesRenderDelegate::DestroyRprim(PXR_NS::HdRprim *rPrim) {
    delete rPrim;
}

PXR_NS::HdSprim *HdPsyclesRenderDelegate::CreateSprim(
    const PXR_NS::TfToken &typeId,
    const PXR_NS::SdfPath &sprimId) {
    if (typeId == PXR_NS::HdPrimTypeTokens->camera) {
        return new PXR_NS::HdPsyclesCamera{sprimId};
    }
    if (typeId == PXR_NS::HdPrimTypeTokens->material) {
        return new PXR_NS::HdPsyclesMaterial{sprimId};
    }
    return new PXR_NS::HdPsyclesLight{typeId, sprimId};
}

PXR_NS::HdSprim *HdPsyclesRenderDelegate::CreateFallbackSprim(
    const PXR_NS::TfToken &typeId) {
    return CreateSprim(typeId, PXR_NS::SdfPath::EmptyPath());
}

void HdPsyclesRenderDelegate::DestroySprim(PXR_NS::HdSprim *sPrim) {
    delete sPrim;
}

PXR_NS::HdBprim *HdPsyclesRenderDelegate::CreateBprim(
    const PXR_NS::TfToken &typeId,
    const PXR_NS::SdfPath &bprimId) {
    if (typeId == PXR_NS::HdPrimTypeTokens->renderBuffer) {
        return new PXR_NS::HdPsyclesRenderBuffer{bprimId};
    }
    return nullptr;
}

PXR_NS::HdBprim *HdPsyclesRenderDelegate::CreateFallbackBprim(
    const PXR_NS::TfToken &typeId) {
    return CreateBprim(typeId, PXR_NS::SdfPath::EmptyPath());
}

void HdPsyclesRenderDelegate::DestroyBprim(PXR_NS::HdBprim *bPrim) {
    delete bPrim;
}

void HdPsyclesRenderDelegate::CommitResources(
    PXR_NS::HdChangeTracker *tracker) {
    (void)tracker;
}

PXR_NS::HdRenderParam *HdPsyclesRenderDelegate::GetRenderParam() const {
    return nullptr;
}

}// namespace psycles::frontend_usd

#endif
