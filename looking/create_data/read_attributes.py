import xml.etree.ElementTree as ET

# Path to the XML file
path_to_file = r'../data/JAAD/annotations_attributes/video_0001_attributes.xml'

# Load the XML file
tree = ET.parse(path_to_file)
root = tree.getroot()

# Path of the output file
output_file = r'../data/JAAD/annotations_attributes/organized_ped_attributes.txt'

with open(output_file, 'w') as file:
    # For each 'pedestrian' element in the XML
    for pedestrian in root.findall(".//pedestrian"):
        # Extract the pedestrian's main attributes
        ped_id = pedestrian.get('id')
        old_id = pedestrian.get('old_id')
        age = pedestrian.get('age')
        gender = pedestrian.get('gender')
        group_size = pedestrian.get('group_size')

        # Write a header for each pedestrian
        file.write(f"Pedestrian ID: {ped_id}\n")
        file.write(f"Old ID: {old_id}\n")
        file.write(f"Age: {age}\n")
        file.write(f"Gender: {gender}\n")
        file.write(f"Group Size: {group_size}\n")
        file.write("Attributes:\n")

        # Iterate over the pedestrian's attributes and write them to the file
        for attr, value in pedestrian.attrib.items():
            if attr not in ['id', 'old_id', 'age', 'gender', 'group_size']:  # Skip the main attributes
                file.write(f"  {attr}: {value}\n")

        file.write("="*40 + "\n\n")  # Separator between pedestrians
