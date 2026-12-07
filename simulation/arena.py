
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle


class NIDARArena:

    FREE = 0
    OCCUPIED = 1

    def __init__(self, resolution=0.1):

        # Arena specifications
        self.width = 15.0
        self.height = 15.0
        self.resolution = resolution
        self.wall_thickness = 0.12

        # Grid dimensions
        self.rows = int(self.height / resolution)
        self.cols = int(self.width / resolution)

        # Occupancy grid
        self.grid = np.zeros(
            (self.rows, self.cols),
            dtype=np.uint8
        )

        # Survivor locations (approximate from reference)
        self.survivors = {
            "S1": (2.5, 3.2),
            "S2": (7.5, 1.4),
            "S3": (11.4, 2.5),
            "S4": (2.5, 9.5),
            "S5": (7.6, 8.3),
            "S6": (13.3, 9.6)
        }

        # Green search/target areas (approximate)
        self.search_zones = [
            (1, 2, 2, 2),
            (6, 0, 2, 2),
            (10, 2, 2, 2),
            (1, 9, 2, 2),
            (7, 7, 2, 2),
            (12, 9, 2, 2)
        ]

        # Maze walls represented in 1-metre grid coordinates.
        # Horizontal: (y, x_start, x_end)
        self.horizontal_walls = [

            (14, 1, 2),
            (14, 3, 9),
            (14, 12, 13),

            (13, 3, 7),
            (13, 9, 10),

            (12, 1, 4),
            (12, 6, 7),
            (12, 8, 14),

            (11, 0, 2),
            (11, 5, 6),
            (11, 7, 12),

            (10, 1, 3),
            (10, 4, 6),
            (10, 6, 9),
            (10, 10, 11),

            (9, 4, 6),
            (9, 8, 9),
            (9, 10, 11),
            (9, 13, 15),

            (8, 3, 4),
            (8, 5, 6),
            (8, 9, 10),
            (8, 12, 13),

            (7, 2, 4),
            (7, 6, 7),
            (7, 10, 12),
            (7, 13, 14),

            (6, 0, 2),
            (6, 5, 6),
            (6, 7, 9),
            (6, 10, 11),
            (6, 14, 15),

            (5, 1, 3),
            (5, 6, 7),
            (5, 9, 11),
            (5, 13, 14),

            (4, 1, 4),
            (4, 7, 10),
            (4, 11, 14),

            (3, 6, 8),
            (3, 9, 10),
            (3, 11, 14),

            (2, 1, 2),
            (2, 4, 6),
            (2, 7, 11),

            (1, 1, 6),
            (1, 7, 11)
        ]

        # Vertical: (x, y_start, y_end)
        self.vertical_walls = [

            (3, 13, 15),
            (12, 13, 15),

            (2, 13, 14),
            (9, 13, 14),
            (10, 13, 14),
            (11, 12, 14),
            (13, 13, 14),
            (14, 13, 14),

            (1, 12, 13),
            (5, 11, 13),
            (8, 12, 13),
            (14, 10, 13),

            (4, 11, 12),
            (7, 11, 12),

            (6, 10, 11),
            (3, 10, 11),
            (5, 10, 11),

            (10, 9, 11),
            (12, 9, 11),
            (9, 9, 10),
            (11, 9, 10),
            (1, 9, 10),

            (3, 8, 9),
            (6, 8, 10),
            (8, 9, 10),
            (7, 8, 9),
            (13, 8, 9),

            (1, 7, 8),
            (2, 7, 8),
            (5, 7, 8),
            (9, 7, 8),
            (14, 7, 8),

            (3, 5, 7),
            (4, 4, 7),
            (6, 6, 7),
            (9, 6, 7),
            (12, 5, 7),
            (13, 5, 7),

            (5, 5, 6),
            (8, 5, 6),
            (11, 5, 6),

            (6, 4, 5),
            (8, 4, 5),
            (11, 4, 5),

            (1, 2, 4),
            (4, 3, 4),
            (6, 3, 4),
            (9, 2, 4),
            (10, 2, 4),
            (11, 2, 4),

            (13, 0, 3),
            (2, 1, 3),
            (5, 2, 3),
            (14, 1, 3),
            (3, 1, 2),
            (6, 0, 2),
            (12, 1, 2)
        ]

        self.build_arena()

    def world_to_grid(self, x, y):
        """Convert world coordinates to grid indices."""

        col = int(x / self.resolution)
        row = int(y / self.resolution)

        return row, col

    def grid_to_world(self, row, col):
        """Convert grid indices to cell-centre coordinates."""

        x = (col + 0.5) * self.resolution
        y = (row + 0.5) * self.resolution

        return x, y

    def mark_wall(self, x1, y1, x2, y2):
        """Rasterize a wall segment into the occupancy grid."""

        r = self.resolution
        half = self.wall_thickness / 2

        col1 = max(0, int(np.floor(min(x1, x2) / r)))
        col2 = min(self.cols, int(np.ceil(max(x1, x2) / r)))

        row1 = max(0, int(np.floor((min(y1, y2) - half) / r)))
        row2 = min(
            self.rows,
            int(np.ceil((max(y1, y2) + half) / r))
        )

        # For horizontal walls, limit rows around wall centre
        if abs(y2 - y1) < 1e-9:
            row1 = max(0, int(np.floor((y1 - half) / r)))
            row2 = min(self.rows, int(np.ceil((y1 + half) / r)))

        # For vertical walls, limit columns around wall centre
        if abs(x2 - x1) < 1e-9:
            col1 = max(0, int(np.floor((x1 - half) / r)))
            col2 = min(self.cols, int(np.ceil((x1 + half) / r)))

        self.grid[row1:row2, col1:col2] = self.OCCUPIED

    def build_arena(self):
        """Construct outer boundary and internal maze."""

        # Outer boundary
        self.mark_wall(0, 15, 15, 15)  # Top
        self.mark_wall(15, 0, 15, 15)  # Right
        self.mark_wall(0, 0, 0, 15)    # Left

        # Bottom boundary: leave opening between x=0 and x=1
        self.mark_wall(1, 0, 15, 0)

        # Internal horizontal walls
        for y, x1, x2 in self.horizontal_walls:
            self.mark_wall(x1, y, x2, y)

        # Internal vertical walls
        for x, y1, y2 in self.vertical_walls:
            self.mark_wall(x, y1, x, y2)

    def visualize(self):

        fig, ax = plt.subplots(figsize=(11, 11))

        # Occupancy grid
        ax.imshow(
            self.grid,
            origin="lower",
            extent=[0, 15, 0, 15],
            cmap="Greys",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        # Search zones
        for x, y, w, h in self.search_zones:

            ax.add_patch(
                Rectangle(
                    (x, y),
                    w,
                    h,
                    facecolor="lightgreen",
                    edgecolor="none",
                    alpha=0.45,
                    zorder=2
                )
            )

        # Draw wall segments for clean visualization
        for y, x1, x2 in self.horizontal_walls:
            ax.plot(
                [x1, x2], [y, y],
                color="#263238",
                linewidth=4,
                solid_capstyle="butt",
                zorder=3
            )

        for x, y1, y2 in self.vertical_walls:
            ax.plot(
                [x, x], [y1, y2],
                color="#263238",
                linewidth=4,
                solid_capstyle="butt",
                zorder=3
            )

        # Outer boundary with entrance opening
        ax.plot([0, 0], [0, 15], color="#263238", linewidth=4)
        ax.plot([0, 15], [15, 15], color="#263238", linewidth=4)
        ax.plot([15, 15], [0, 15], color="#263238", linewidth=4)
        ax.plot([1, 15], [0, 0], color="#263238", linewidth=4)

        # Survivor locations
        for name, (x, y) in self.survivors.items():

            ax.scatter(
                x, y,
                color="#D13B2E",
                edgecolors="white",
                linewidths=1.5,
                s=140,
                zorder=5
            )

            ax.text(
                x + 0.2,
                y,
                name,
                color="#D13B2E",
                fontsize=12,
                weight="bold",
                zorder=6
            )

        # Launch area outside the arena
        launch = Rectangle(
            (-0.4, -1.0),
            1.2,
            0.8,
            facecolor="lightgray",
            edgecolor="gray",
            linewidth=1.5,
            clip_on=False
        )

        ax.add_patch(launch)

        ax.scatter(
            0.2, -0.6,
            marker="s",
            s=180,
            color="green",
            edgecolors="black",
            clip_on=False,
            zorder=6
        )

        ax.text(
            1.2, -0.6,
            "LAUNCH AREA",
            color="darkgreen",
            weight="bold",
            va="center",
            clip_on=False
        )

        # Arena grid
        ax.set_xticks(np.arange(0, 16, 1))
        ax.set_yticks(np.arange(0, 16, 1))
        ax.grid(color="gray", alpha=0.18)

        ax.set_xlim(-1.2, 15.5)
        ax.set_ylim(-1.5, 15.5)

        ax.set_aspect("equal")

        ax.set_title(
            "NIDAR AirMouse - Reference Arena",
            fontsize=16,
            weight="bold"
        )

        ax.set_xlabel("X (metres)")
        ax.set_ylabel("Y (metres)")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":

    arena = NIDARArena(resolution=0.1)

    print("NIDAR ARENA")
    print("---------------------------")

    print("Width:", arena.width, "m")
    print("Height:", arena.height, "m")

    print("Grid dimensions:", arena.grid.shape)

    print("Resolution:", arena.resolution, "m/cell")

    print(
        "Occupied cells:",
        np.count_nonzero(arena.grid)
    )

    print(
        "Free cells:",
        np.count_nonzero(arena.grid == arena.FREE)
    )

    arena.visualize()
