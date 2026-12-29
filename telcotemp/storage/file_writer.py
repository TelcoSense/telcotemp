import os
import numpy as np


class FileWriter:
    """Saves interpolation grids to files."""

    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        paths = config.get_paths()
        
        # Enable saving based on config for both modes
        if config.is_grid_saving_enabled():
            self.save_dir = paths.get("saved_grids_dir", "saved_grids")
        else:
            self.save_dir = None

    def save_grid(self, grid_x, grid_y, grid_z, image_name, *, realtime_time=None):
        """Save grid as .npz file."""
        if self.save_dir is None:
            # Saving is disabled in the config
            return

        base_name = os.path.splitext(image_name)[0]
        directory = self.save_dir
        if realtime_time is not None:
            # Both products may have identical timestamps and median temperatures.
            directory = self.config.realtime_dir(
                os.path.join(directory, self.config.mode), realtime_time
            )
        file_path = os.path.join(directory, f"{base_name}.npz")

        try:
            os.makedirs(directory, exist_ok=True)
            np.savez_compressed(
                file_path, grid_x=grid_x, grid_y=grid_y, grid_z=grid_z
            )
            self.logger.info(f"Saved grid to {file_path}")
        except Exception as e:
            self.logger.error(f"Error saving grid: {e}")
