from matplotlib.animation import FuncAnimation
import numpy as np
from stl import mesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import defaultdict

# open an svg file and generate points along each path with a specified spacing
def svg_to_points(svg_file, spacing=1.0):
    from xml.dom import minidom
    from svg.path import parse_path

    svg_string = open(svg_file).read()
    points = []
    svg_dom = minidom.parseString(svg_string)

    path_strings = [path.getAttribute('d') for path in svg_dom.getElementsByTagName('path')]

    for path_string in path_strings:
        path_data = parse_path(path_string)
        length = path_data.length()
        num_points = int(length // spacing)
        for i in range(num_points + 1):
            point = path_data.point(i / num_points)
            points.append((point.real, point.imag))

    return points

# draw the points in 2D space and add circles at each point with defined radius
def draw_points_2d(points, radius=5):
    x, y = zip(*points)
    plt.figure()
    plt.scatter(x, y, s=1)
    plt.axis('equal')
    for (xi, yi) in points:
        circle = plt.Circle((xi, yi), radius, color='r', fill=False)
        plt.gca().add_artist(circle)
    plt.show()  

# generate circles with defined radius at each point and save them to an svg file
def points_to_svg(points, output_file, radius=5):
    from xml.dom.minidom import Document

    doc = Document()
    svg = doc.createElement('svg')
    svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
    svg.setAttribute('version', '1.1')
    doc.appendChild(svg)

    for (x, y) in points:
        circle = doc.createElement('circle')
        circle.setAttribute('cx', str(x))
        circle.setAttribute('cy', str(y))
        circle.setAttribute('r', str(radius))
        circle.setAttribute('stroke', 'black')
        circle.setAttribute('stroke-width', '1')
        circle.setAttribute('fill', 'none')
        svg.appendChild(circle)

    with open(output_file, 'w') as f:
        f.write(doc.toxml())


# example usage
svg_file = 'C:\\Users\\mosiv\\Documents\\DIY Projects\\scratch hologram\\svg\\clock_hand_75mm.svg'  # replace with your svg file path
spacing = 1.0  # spacing between points
radius = 20  # radius of circles to draw at each point
points = svg_to_points(svg_file, spacing)
draw_points_2d(points, radius)
# name of outfile is original name with _circles.svg appended
points_to_svg(points, svg_file.replace('.svg', '_circles.svg'), radius) # save to output svg file
