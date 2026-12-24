"""Blender extension entry points.

Offline tools also use psycles._export. Load the Blender runtime only when
Blender registers the renderer, so host tools never need bpy or a DLL.
"""


def register() -> None:
    from . import registration

    registration.register()


def unregister() -> None:
    from . import registration

    registration.unregister()
