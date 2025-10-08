from matplotlib.animation import FuncAnimation
import numpy as np
from stl import mesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import defaultdict
import svgwrite

#create a class faces with the attributes edges and normals
class Face:
    def __init__(self, vertices, normal):
        self.vertices = vertices
        self.normal = normal
        self.edges = [
            (vertices[0], vertices[1]),
            (vertices[1], vertices[2]),
            (vertices[2], vertices[0])
        ]

def extract_and_sample_edges(file_path: str, point_spacing: float, angle_threshold_deg: float = 30) -> np.ndarray:
    """
    Loads an STL file, identifies sharp edges by comparing adjacent face normals,
    and samples points along those edges.

    Args:
        file_path (str): The path to the STL file.
        point_spacing (float): The desired distance between sampled points.
        angle_threshold_deg (float): The minimum angle in degrees between face normals
                                      to classify an edge as "sharp".

    Returns:
        np.ndarray: A NumPy array of coordinates for all sampled points.
    """
    try:
        the_mesh = mesh.Mesh.from_file(file_path)
    except Exception as e:
        print(f"Error loading STL file: {e}")
        return np.array([])

    # create faces
    faces = [Face(the_mesh.vectors[i], the_mesh.normals[i]) for i in range(len(the_mesh.vectors))]

    # Iterate through all faces
    sampled_points = []
    for face in faces:
        # find common edge with other faces, note that start and end vertices may be swapped
        for other_face in faces:
            if face != other_face:
                common_edges = []
                for edge in face.edges:
                    for other_edge in other_face.edges:
                        if (np.allclose(edge[0], other_edge[0]) and np.allclose(edge[1], other_edge[1])) or \
                           (np.allclose(edge[0], other_edge[1]) and np.allclose(edge[1], other_edge[0])):
                            common_edges.append(edge)
                
                # for a common edge calculate the dot product of the normals
                if common_edges:
                    for edge in common_edges:
                        dot_product = np.dot(face.normal, other_face.normal)
                        angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
                        angle_deg = np.degrees(angle)
                        # For each sharp edge, sample points along it
                        if angle_deg > angle_threshold_deg:
                            start_v, end_v = edge
                            length = np.linalg.norm(end_v - start_v)
                            if length > 1e-6: # Check for a non-zero length to prevent division by zero
                                num_points = int(length / point_spacing)
                                for i in range(num_points + 1):
                                    t = i * point_spacing / length
                                    point = start_v + t * (end_v - start_v)
                                    if not any(np.allclose(point, p) for p in sampled_points):
                                        sampled_points.append(point)

    return np.array(sampled_points)

def rotate_sampled_points(points: np.ndarray, angle_x: float, angle_y: float, angle_z: float) -> np.ndarray:
    """
    Rotates the sampled points around the X, Y, and Z axes.

    Args:
        points (np.ndarray): The array of sampled points to rotate.
        angle_x (float): Rotation angle around the X-axis in degrees.
        angle_y (float): Rotation angle around the Y-axis in degrees.
        angle_z (float): Rotation angle around the Z-axis in degrees.

    Returns:
        np.ndarray: The rotated points.
    """
    # Convert angles from degrees to radians
    ax = np.radians(angle_x)
    ay = np.radians(angle_y)
    az = np.radians(angle_z)

    # Rotation matrices
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(ax), -np.sin(ax)],
                   [0, np.sin(ax), np.cos(ax)]])
    
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)],
                   [0, 1, 0],
                   [-np.sin(ay), 0, np.cos(ay)]])
    
    Rz = np.array([[np.cos(az), -np.sin(az), 0],
                   [np.sin(az), np.cos(az), 0],
                   [0, 0, 1]])
    
    # Combined rotation matrix
    R = Rz @ Ry @ Rx

    # Rotate all points
    rotated_points = points @ R.T
    return rotated_points

# translate all points so that the minimum z value is at a given distance from the origin
def translate_points(points: np.ndarray, distance: float) -> np.ndarray:
    min_z = np.min(points[:, 2])
    translation = distance - min_z
    points[:, 2] += translation
    return points


# project points onto XY plane
def projection(points: np.ndarray) -> np.ndarray:
    p1 = np.array([points[:, 0], points[:, 1], np.zeros_like(points[:, 2])]).T    # projection on the XY plane
    p1 = np.unique(p1, axis=0)  # remove duplicate points
    print(f"Projected points: {len(p1)}")
    return p1


# Generate points on a circle with a given radius and center
def draw_circle(ax, center: np.ndarray, radius: float):
    theta = np.linspace(0, 2 * np.pi, 100)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    z = np.zeros_like(x)
    ax.plot(x, y, z, color='r')


# generate circles at each point in p1 with radius equal to distance and save them to an svg file
def save_circles_to_svg(p1: np.ndarray, radius: float, filename: str):
    dwg = svgwrite.Drawing(filename, profile='tiny')
    for i, point in enumerate(p1):
        dwg.add(dwg.circle(center=(point[0], point[1]), r=radius, fill='none', stroke='red'))
    dwg.save()
    print(f"SVG file saved as {filename}")


# Visualize the points in 3D
def visualize_3d(points: np.ndarray):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()

# draw an animation of the points rotating around the z axis viewed from an angle
def animate_rotation(points: np.ndarray, angle: float, num_frames: int = 100):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim(np.min(points[:, 0]), np.max(points[:, 0]))
    ax.set_ylim(np.min(points[:, 1]), np.max(points[:, 1]))
    ax.set_zlim(np.min(points[:, 2]), np.max(points[:, 2]))
    scat = ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1)

    def update(frame):
        ax.view_init(elev=angle, azim=frame * (360 / num_frames))
        return scat,

    ani = FuncAnimation(fig, update, frames=num_frames, interval=100)
    plt.show()


# Example usage
stl_file_path = "C:\\Users\\mosiv\\Documents\\DIY Projects\\scratch hologram\\stl\\3D_model_of_a_Cube.stl" #path to your STL file
point_spacing = 2 # distance between sampled points in mm
angle_threshold_deg = 30 # angle threshold for edge sampling
angle_x = 35.264 # rotation angle around x-axis
angle_y = 45 # rotation angle around y-axis
angle_z = 0 # rotation angle around z-axis
radius = 50 # radius of circles to draw at each projected point

# Generate sampled points from the STL file
all_sampled_points = extract_and_sample_edges(stl_file_path, point_spacing, angle_threshold_deg)
print(f"Total sampled points: {len(all_sampled_points)}")

# Rotate the points
rotated_points = rotate_sampled_points(all_sampled_points, angle_x, angle_y, angle_z)

# Animate the rotation of the points, view from above
animate_rotation(rotated_points, 90)

# Generate projection for the rotated points
p1 = projection(rotated_points)

# draw the translated points and draw circles at p1 with radius equal to distance
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(rotated_points[:, 0], rotated_points[:, 1], rotated_points[:, 2], s=1)
for i, point in enumerate(p1):
    draw_circle(ax, point[:2], radius)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.show()

# save the circles to a svg file using the original file name
svg_filename = stl_file_path.replace('.stl', '_2D_circles.svg')
save_circles_to_svg(p1, radius, svg_filename)
