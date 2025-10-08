import re
import ezdxf

def parse_arc_line(line):
    # Example line: #arc 0: 12.1991718638553 -0.59319097181765 3.75889721326999 315 225
    match = re.match(r"#arc \d+: ([\d\.\-]+) ([\d\.\-]+) ([\d\.\-]+) ([\d\.\-]+) ([\d\.\-]+)", line)
    if match:
        x, y, radius, end_angle, start_angle = map(float, match.groups())
        return x, y, radius, start_angle, end_angle
    return None

def read_ascii_file(filename):
    arcs = []
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith("#arc"):
                arc = parse_arc_line(line)
                if arc:
                    arcs.append(arc)
    return arcs

def write_dxf(arcs, output_filename):
    doc = ezdxf.new('R2010')
    msp = doc.modelspace()
    for x, y, radius, start_angle, end_angle in arcs:
        msp.add_arc(center=(x, y), radius=radius, start_angle=start_angle, end_angle=end_angle)
    doc.saveas(output_filename)

if __name__ == "__main__":
    input_file = r"C:\Users\mosiv\Documents\DIY Projects\scratch hologram\abrasion-hologram-printer-main\Arc Files\Torus.arc"  # Change to your ASCII file name
    output_file = r"C:\Users\mosiv\Documents\DIY Projects\scratch hologram\abrasion-hologram-printer-main\Arc Files\Torus.dxf"
    arcs = read_ascii_file(input_file)
    write_dxf(arcs, output_file)
    print(f"Saved {len(arcs)} arcs to {output_file}")