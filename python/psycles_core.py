"""Zero-Blender Python wrapper and DirectMaterialBuilder around psycles_capi."""

from __future__ import annotations

import ctypes
import os
import pathlib
import sys
from typing import Iterable, Optional, Sequence, Tuple

PSYCLES_CORE_CAPI_VERSION = 1

SCHEDULER_AUTO = 0xFFFFFFFF
SCHEDULER_MEGAKERNEL = 0
SCHEDULER_MEGAKERNEL_PER_SAMPLE = 1
SCHEDULER_WAVEFRONT = 2
SCHEDULER_WAVEFRONT_GRAPH = 3
SCHEDULER_WAVEFRONT_STAGED = 4
SCHEDULER_PERSISTENT = 5

SPECTRUM_SRGB = 0
SPECTRUM_XYZ3 = 1
SPECTRUM_HERO_4 = 2
SPECTRUM_HERO_8 = 3
SPECTRUM_ONE = 4

SAMPLER_TABULATED_SOBOL = 0
SAMPLER_SOBOL_BURLEY = 1
SAMPLER_PMJ02BN = 2
SAMPLER_INDEPENDENT = 3

CAUSTICS_NONE = 0
CAUSTICS_MNEE = 1
CAUSTICS_SMS = 2


class CoreEngineConfig(ctypes.Structure):
    _fields_ = [
        ("cache_dir", ctypes.c_char_p),
        ("scheduler", ctypes.c_uint32),
        ("wavefront_frame_capacity", ctypes.c_uint32),
        ("wavefront_execution_block_size", ctypes.c_uint32),
        ("enable_fast_math", ctypes.c_uint8),
        ("staged_surface_sorting", ctypes.c_uint8),
        ("staged_direct_light_queue", ctypes.c_uint8),
        ("dynamic_material_parameters", ctypes.c_uint8),
    ]


class CoreCameraDesc(ctypes.Structure):
    _fields_ = [
        ("projection", ctypes.c_uint32),
        ("sensor_fit", ctypes.c_uint32),
        ("transform", ctypes.c_float * 16),
        ("field_of_view", ctypes.c_float),
        ("horizontal_field_of_view", ctypes.c_float),
        ("orthographic_scale", ctypes.c_float),
        ("lens_shift_x", ctypes.c_float),
        ("lens_shift_y", ctypes.c_float),
        ("near_clip", ctypes.c_float),
        ("far_clip", ctypes.c_float),
        ("aperture_radius", ctypes.c_float),
        ("focal_distance", ctypes.c_float),
        ("aperture_blades", ctypes.c_uint32),
        ("aperture_rotation", ctypes.c_float),
        ("aperture_ratio", ctypes.c_float),
    ]


class CoreMeshDesc(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("positions_xyz", ctypes.POINTER(ctypes.c_float)),
        ("vertex_count", ctypes.c_size_t),
        ("normals_xyz", ctypes.POINTER(ctypes.c_float)),
        ("normal_count", ctypes.c_size_t),
        ("uvs_xy", ctypes.POINTER(ctypes.c_float)),
        ("uv_count", ctypes.c_size_t),
        ("triangles_u32", ctypes.POINTER(ctypes.c_uint32)),
        ("triangle_count", ctypes.c_size_t),
        ("triangle_material_slots", ctypes.POINTER(ctypes.c_uint32)),
        ("material_ids", ctypes.POINTER(ctypes.c_uint64)),
        ("material_slot_count", ctypes.c_size_t),
    ]


class CoreRenderParams(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("window_x", ctypes.c_uint32),
        ("window_y", ctypes.c_uint32),
        ("window_width", ctypes.c_uint32),
        ("window_height", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("transparent_background", ctypes.c_uint8),
        ("pixel_filter", ctypes.c_uint8),
        ("filter_width", ctypes.c_float),
        ("spectrum_model", ctypes.c_uint8),
        ("sampler_model", ctypes.c_uint8),
        ("caustics_method", ctypes.c_uint8),
        ("sms_unbiased", ctypes.c_uint8),
        ("sms_max_trials", ctypes.c_uint32),
    ]


class CoreSceneUpdateStats(ctypes.Structure):
    _fields_ = [
        ("updated", ctypes.c_uint8),
        ("requires_session_reset", ctypes.c_uint8),
        ("blas_rebuilt", ctypes.c_uint8),
        ("tlas_rebuilt", ctypes.c_uint8),
        ("lights_rebuilt", ctypes.c_uint8),
        ("materials_rebuilt", ctypes.c_uint8),
        ("blas_build_count", ctypes.c_uint64),
        ("tlas_build_count", ctypes.c_uint64),
        ("new_revision", ctypes.c_uint64),
    ]


def _default_capi_filename() -> str:
    if sys.platform == "win32":
        return "psycles_capi.dll"
    if sys.platform == "darwin":
        return "libpsycles_capi.dylib"
    return "libpsycles_capi.so"


_DLL_DIR_HANDLES: list[object] = []


def load_capi(lib_path: Optional[os.PathLike[str] | str] = None) -> ctypes.CDLL:
    if lib_path is None:
        env_path = os.environ.get("PSYCLES_CAPI_LIB")
        if env_path:
            lib_path = env_path
    if lib_path is None:
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        candidates = [
            repo_root / "build" / "bin" / _default_capi_filename(),
            repo_root.parent / "build_main" / "bin" / _default_capi_filename(),
        ]
        for cand in candidates:
            if cand.is_file():
                lib_path = cand
                break
    if lib_path is None:
        lib_path = _default_capi_filename()
    lib_path = pathlib.Path(lib_path)
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        search_dirs: list[pathlib.Path] = []
        if lib_path.parent.is_dir():
            search_dirs.append(lib_path.parent)
            if lib_path.parent.parent.is_dir():
                search_dirs.append(lib_path.parent.parent)
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if entry:
                p = pathlib.Path(entry)
                if p.is_dir():
                    search_dirs.append(p)
        seen: set[str] = set()
        for d in search_dirs:
            key = os.path.normcase(os.path.abspath(str(d)))
            if key in seen:
                continue
            seen.add(key)
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(key))
            except OSError:
                pass
    lib = ctypes.CDLL(str(lib_path))
    _configure_signatures(lib)
    return lib


def _configure_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    u8 = ctypes.c_uint8
    f32 = ctypes.c_float
    cp = ctypes.c_char_p
    sz = ctypes.c_size_t

    lib.psycles_core_capi_version.argtypes = []
    lib.psycles_core_capi_version.restype = u32

    lib.psycles_core_probe_backends.argtypes = [cp, ctypes.c_char_p, sz]
    lib.psycles_core_probe_backends.restype = u32

    lib.psycles_core_engine_create.argtypes = [
        cp, cp, ctypes.POINTER(CoreEngineConfig), ctypes.c_char_p, sz
    ]
    lib.psycles_core_engine_create.restype = vp
    lib.psycles_core_engine_destroy.argtypes = [vp]

    lib.psycles_core_scene_builder_create.argtypes = []
    lib.psycles_core_scene_builder_create.restype = vp
    lib.psycles_core_scene_builder_destroy.argtypes = [vp]

    lib.psycles_core_scene_builder_add_diffuse_material.argtypes = [
        vp, cp, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_diffuse_material.restype = u64

    lib.psycles_core_scene_builder_add_pbr_material.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_pbr_material.restype = u64

    lib.psycles_core_scene_builder_add_dispersive_glass_material.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_dispersive_glass_material.restype = u64

    lib.psycles_core_scene_builder_add_conductor_material.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_conductor_material.restype = u64

    lib.psycles_core_scene_builder_add_thin_film_material.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32, f32, u8
    ]
    lib.psycles_core_scene_builder_add_thin_film_material.restype = u64

    lib.psycles_core_scene_builder_add_principled_volume_material.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_principled_volume_material.restype = u64

    lib.psycles_core_scene_builder_add_random_walk_sss_material.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_random_walk_sss_material.restype = u64

    lib.psycles_core_scene_builder_add_emissive_material.argtypes = [
        vp, cp, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_emissive_material.restype = u64

    lib.psycles_core_scene_builder_set_background_color.argtypes = [
        vp, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_set_background_color.restype = u64

    lib.psycles_core_scene_builder_add_mesh.argtypes = [
        vp, ctypes.POINTER(CoreMeshDesc)
    ]
    lib.psycles_core_scene_builder_add_mesh.restype = u64

    lib.psycles_core_scene_builder_add_instance.argtypes = [
        vp, cp, u64, ctypes.POINTER(f32)
    ]
    lib.psycles_core_scene_builder_add_instance.restype = u64

    lib.psycles_core_scene_builder_add_point_light.argtypes = [
        vp, cp, f32, f32, f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_point_light.restype = u64

    lib.psycles_core_scene_builder_add_area_light.argtypes = [
        vp, cp, ctypes.POINTER(f32), f32, f32, f32, f32, f32, f32
    ]
    lib.psycles_core_scene_builder_add_area_light.restype = u64

    lib.psycles_core_scene_builder_set_camera.argtypes = [
        vp, ctypes.POINTER(CoreCameraDesc)
    ]
    lib.psycles_core_scene_builder_set_camera.restype = u64

    lib.psycles_core_scene_compile.argtypes = [vp, vp, ctypes.c_char_p, sz]
    lib.psycles_core_scene_compile.restype = vp
    lib.psycles_core_scene_destroy.argtypes = [vp]

    lib.psycles_core_session_create.argtypes = [
        vp, vp, ctypes.POINTER(CoreRenderParams), ctypes.c_char_p, sz
    ]
    lib.psycles_core_session_create.restype = vp
    lib.psycles_core_session_render_samples.argtypes = [
        vp, u32, u32, u32, u8, ctypes.c_char_p, sz
    ]
    lib.psycles_core_session_render_samples.restype = ctypes.c_int
    lib.psycles_core_session_get_combined_rgba.argtypes = [
        vp,
        ctypes.POINTER(ctypes.POINTER(f32)),
        ctypes.POINTER(u32),
        ctypes.POINTER(u32),
    ]
    lib.psycles_core_session_get_combined_rgba.restype = ctypes.c_int
    lib.psycles_core_session_destroy.argtypes = [vp]
    lib.psycles_core_shutdown_runtime.argtypes = []


class DirectMaterialBuilder:
    """Typed Python facade over CAPI DirectMaterialBuilder functions."""

    def __init__(self, lib: ctypes.CDLL, builder_handle: int) -> None:
        self._lib = lib
        self._h = builder_handle

    def diffuse(
        self, name: str, color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
        roughness: float = 0.0
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_diffuse_material(
            self._h, name.encode("utf-8"), *color, roughness
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add diffuse material {name}")
        return int(mid)

    def pbr(
        self,
        name: str,
        base_color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
        metallic: float = 0.0,
        roughness: float = 0.5,
        ior: float = 1.5,
        transmission: float = 0.0,
        dispersion_abbe: float = 0.0,
        emission_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        emission_strength: float = 0.0,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_pbr_material(
            self._h,
            name.encode("utf-8"),
            *base_color,
            metallic,
            roughness,
            ior,
            transmission,
            dispersion_abbe,
            *emission_color,
            emission_strength,
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add PBR material {name}")
        return int(mid)

    def dispersive_glass(
        self,
        name: str,
        color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        roughness: float = 0.0,
        ior: float = 1.52,
        abbe_number: float = 28.0,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_dispersive_glass_material(
            self._h, name.encode("utf-8"), *color, roughness, ior, abbe_number
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add dispersive glass {name}")
        return int(mid)

    def conductor(
        self,
        name: str,
        base_color: Tuple[float, float, float] = (0.944, 0.776, 0.373),
        edge_tint: Tuple[float, float, float] = (0.998, 0.981, 0.751),
        roughness: float = 0.15,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_conductor_material(
            self._h, name.encode("utf-8"), *base_color, *edge_tint, roughness
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add conductor {name}")
        return int(mid)

    def thin_film(
        self,
        name: str,
        color: Tuple[float, float, float] = (0.85, 0.85, 0.85),
        roughness: float = 0.05,
        base_ior: float = 1.5,
        film_thickness_nm: float = 450.0,
        film_ior: float = 1.38,
        metallic_substrate: bool = False,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_thin_film_material(
            self._h,
            name.encode("utf-8"),
            *color,
            roughness,
            base_ior,
            film_thickness_nm,
            film_ior,
            1 if metallic_substrate else 0,
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add thin film {name}")
        return int(mid)

    def principled_volume(
        self,
        name: str,
        color: Tuple[float, float, float] = (0.7, 0.7, 0.7),
        density: float = 1.0,
        anisotropy: float = 0.0,
        absorption_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_principled_volume_material(
            self._h, name.encode("utf-8"), *color, density, anisotropy, *absorption_color
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add principled volume {name}")
        return int(mid)

    def random_walk_sss(
        self,
        name: str,
        color: Tuple[float, float, float] = (0.85, 0.55, 0.45),
        scale: float = 0.02,
        radius: Tuple[float, float, float] = (1.0, 0.35, 0.2),
        ior: float = 1.4,
        roughness: float = 0.8,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_random_walk_sss_material(
            self._h, name.encode("utf-8"), *color, scale, *radius, ior, roughness
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add random-walk SSS {name}")
        return int(mid)

    def emissive(
        self,
        name: str,
        color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        strength: float = 1.0,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_add_emissive_material(
            self._h, name.encode("utf-8"), *color, strength
        )
        if mid == 0:
            raise RuntimeError(f"Failed to add emissive {name}")
        return int(mid)

    def background(
        self,
        color: Tuple[float, float, float] = (0.05, 0.05, 0.05),
        strength: float = 1.0,
    ) -> int:
        mid = self._lib.psycles_core_scene_builder_set_background_color(
            self._h, *color, strength
        )
        if mid == 0:
            raise RuntimeError("Failed to set background color")
        return int(mid)


class CoreEngine:
    def __init__(
        self,
        runtime_dir: os.PathLike[str] | str,
        backend: str = "fallback",
        scheduler: int = SCHEDULER_AUTO,
        capi_lib: Optional[ctypes.CDLL] = None,
    ) -> None:
        self.lib = capi_lib or load_capi(
            pathlib.Path(runtime_dir) / _default_capi_filename()
        )
        cfg = CoreEngineConfig(
            cache_dir=None,
            scheduler=scheduler,
            wavefront_frame_capacity=4096,
            wavefront_execution_block_size=0,
            enable_fast_math=1,
            staged_surface_sorting=1,
            staged_direct_light_queue=1,
            dynamic_material_parameters=1,
        )
        err = ctypes.create_string_buffer(1024)
        self._handle = self.lib.psycles_core_engine_create(
            str(runtime_dir).encode("utf-8"),
            backend.encode("utf-8"),
            ctypes.byref(cfg),
            err,
            ctypes.sizeof(err),
        )
        if not self._handle:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))

    def create_scene_builder(self) -> "CoreSceneBuilder":
        return CoreSceneBuilder(self.lib)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.psycles_core_engine_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CoreEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CoreSceneBuilder:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        self._handle = lib.psycles_core_scene_builder_create()
        if not self._handle:
            raise RuntimeError("psycles_core_scene_builder_create failed")
        self.materials = DirectMaterialBuilder(lib, self._handle)

    def add_mesh(
        self,
        name: str,
        positions_xyz: Sequence[float],
        triangles_u32: Sequence[int],
        material_ids: Sequence[int],
        normals_xyz: Optional[Sequence[float]] = None,
        uvs_xy: Optional[Sequence[float]] = None,
        triangle_material_slots: Optional[Sequence[int]] = None,
    ) -> int:
        pos_arr = (ctypes.c_float * len(positions_xyz))(*positions_xyz)
        tri_arr = (ctypes.c_uint32 * len(triangles_u32))(*triangles_u32)
        mat_arr = (ctypes.c_uint64 * len(material_ids))(*material_ids)
        norm_arr = (
            (ctypes.c_float * len(normals_xyz))(*normals_xyz)
            if normals_xyz
            else None
        )
        uv_arr = (
            (ctypes.c_float * len(uvs_xy))(*uvs_xy) if uvs_xy else None
        )
        slot_arr = (
            (ctypes.c_uint32 * len(triangle_material_slots))(*triangle_material_slots)
            if triangle_material_slots
            else None
        )
        desc = CoreMeshDesc(
            name=name.encode("utf-8"),
            positions_xyz=pos_arr,
            vertex_count=len(positions_xyz) // 3,
            normals_xyz=norm_arr,
            normal_count=(len(normals_xyz) // 3) if normals_xyz else 0,
            uvs_xy=uv_arr,
            uv_count=(len(uvs_xy) // 2) if uvs_xy else 0,
            triangles_u32=tri_arr,
            triangle_count=len(triangles_u32) // 3,
            triangle_material_slots=slot_arr,
            material_ids=mat_arr,
            material_slot_count=len(material_ids),
        )
        gid = self.lib.psycles_core_scene_builder_add_mesh(
            self._handle, ctypes.byref(desc)
        )
        if gid == 0:
            raise RuntimeError(f"Failed to add mesh {name}")
        return int(gid)

    def add_instance(
        self,
        name: str,
        geometry_id: int,
        transform_col_major: Optional[Sequence[float]] = None,
    ) -> int:
        tfm_ptr = None
        if transform_col_major is not None:
            tfm_arr = (ctypes.c_float * 16)(*transform_col_major)
            tfm_ptr = tfm_arr
        iid = self.lib.psycles_core_scene_builder_add_instance(
            self._handle, name.encode("utf-8"), geometry_id, tfm_ptr
        )
        if iid == 0:
            raise RuntimeError(f"Failed to add instance {name}")
        return int(iid)

    def add_point_light(
        self,
        name: str,
        pos: Tuple[float, float, float],
        color: Tuple[float, float, float],
        power: float,
        radius: float = 0.25,
    ) -> int:
        lid = self.lib.psycles_core_scene_builder_add_point_light(
            self._handle, name.encode("utf-8"), *pos, *color, power, radius
        )
        if lid == 0:
            raise RuntimeError(f"Failed to add point light {name}")
        return int(lid)

    def set_camera(
        self,
        transform_col_major: Sequence[float],
        fov_y_rad: float = 0.78539816,
    ) -> int:
        cam = CoreCameraDesc(
            projection=0,
            sensor_fit=2,
            transform=(ctypes.c_float * 16)(*transform_col_major),
            field_of_view=fov_y_rad,
            horizontal_field_of_view=fov_y_rad,
            orthographic_scale=1.0,
            lens_shift_x=0.0,
            lens_shift_y=0.0,
            near_clip=0.05,
            far_clip=100.0,
            aperture_radius=0.0,
            focal_distance=0.0,
            aperture_blades=0,
            aperture_rotation=0.0,
            aperture_ratio=1.0,
        )
        cid = self.lib.psycles_core_scene_builder_set_camera(
            self._handle, ctypes.byref(cam)
        )
        if cid == 0:
            raise RuntimeError("Failed to set camera")
        return int(cid)

    def compile(self, engine: CoreEngine) -> "CoreScene":
        err = ctypes.create_string_buffer(1024)
        scene_h = self.lib.psycles_core_scene_compile(
            engine._handle, self._handle, err, ctypes.sizeof(err)
        )
        if not scene_h:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return CoreScene(self.lib, scene_h)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.psycles_core_scene_builder_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CoreSceneBuilder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CoreScene:
    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self.lib = lib
        self._handle = handle

    def create_session(
        self,
        engine: CoreEngine,
        width: int,
        height: int,
        spectrum_model: int = SPECTRUM_SRGB,
        sampler_model: int = SAMPLER_TABULATED_SOBOL,
        caustics_method: int = CAUSTICS_NONE,
    ) -> "CoreSession":
        params = CoreRenderParams(
            width=width,
            height=height,
            window_x=0,
            window_y=0,
            window_width=0,
            window_height=0,
            seed=17,
            transparent_background=0,
            pixel_filter=0,
            filter_width=1.0,
            spectrum_model=spectrum_model,
            sampler_model=sampler_model,
            caustics_method=caustics_method,
            sms_unbiased=1,
            sms_max_trials=64,
        )
        err = ctypes.create_string_buffer(1024)
        sess_h = self.lib.psycles_core_session_create(
            engine._handle, self._handle, ctypes.byref(params), err, ctypes.sizeof(err)
        )
        if not sess_h:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        return CoreSession(self.lib, sess_h)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.psycles_core_scene_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CoreScene":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CoreSession:
    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self.lib = lib
        self._handle = handle

    def render(self, samples: int, flip_y: bool = False) -> Tuple[int, int, list[float]]:
        err = ctypes.create_string_buffer(1024)
        ok = self.lib.psycles_core_session_render_samples(
            self._handle,
            0,
            samples,
            samples,
            1 if flip_y else 0,
            err,
            ctypes.sizeof(err),
        )
        if ok != 1:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        ptr = ctypes.POINTER(ctypes.c_float)()
        w = ctypes.c_uint32()
        h = ctypes.c_uint32()
        if (
            self.lib.psycles_core_session_get_combined_rgba(
                self._handle, ctypes.byref(ptr), ctypes.byref(w), ctypes.byref(h)
            )
            != 1
        ):
            raise RuntimeError("get_combined_rgba failed")
        total = int(w.value) * int(h.value) * 4
        pixels = [ptr[i] for i in range(total)]
        return int(w.value), int(h.value), pixels

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.psycles_core_session_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "CoreSession":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
