"""Microduck task package (install-time patches to the pinned mjlab build).

`mjlab.tasks.velocity.mdp.velocity_command.UniformVelocityCommand.create_gui`
builds "Max lin_vel_x" sliders with `min=0.1`, which trips viser's
`assert max >= value >= min` when a task carries a zero-width twist range
(the standup/recovery envs do). The viewer then aborts in `setup()` and the
process exits, so the browser gets a dead port. Skipping the GUI for that term
keeps the physics viewer usable; training never calls this path.
"""


def _patch_zero_range_velocity_gui() -> None:
    try:
        from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
    except Exception:
        return
    original = UniformVelocityCommand.create_gui
    if getattr(original, "_microduck_zero_range_guard", False):
        return

    def create_gui(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except AssertionError:
            return None

    create_gui._microduck_zero_range_guard = True
    UniformVelocityCommand.create_gui = create_gui


_patch_zero_range_velocity_gui()