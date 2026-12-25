import xml.etree.ElementTree as ET

# Path to the XML file
path_to_file = r'../data/JAAD/annotations_appearance/video_0001_appearance.xml'

# Load the XML file
tree = ET.parse(path_to_file)
root = tree.getroot()

# Path of the output file
output_file = r'../data/JAAD/annotations_appearance/organized_output.txt'

with open(output_file, 'w') as file:
    for track in root.findall(".//track"):  # Find each "track" in the XML
        track_id = track.get('id')
        label = track.get('label')
        old_id = track.get('old_id')

        # Write the track header
        file.write(f"Track ID: {track_id}\n")
        file.write(f"Label: {label}\n")
        file.write(f"Old ID: {old_id}\n")
        file.write("="*40 + "\n")  # Separator

        for box in track.findall(".//box"):  # Find each "box" inside the "track"
            frame = box.get('frame')
            file.write(f"  Frame: {frame}\n")
            file.write("  Attributes:\n")

            # Iterate over the box attributes and write them indented
            for attr, value in box.attrib.items():
                if attr != "frame":  # Skip the frame, already written
                    file.write(f"    {attr}: {value}\n")
            
            file.write("-"*30 + "\n")  # Separator for each box

        file.write("\n")  # Add a blank line between tracks
