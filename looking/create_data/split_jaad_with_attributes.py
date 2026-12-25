from utils import *
import os

# Set the paths directly here
data = "JAAD"
gt_file = r"../data/JAAD/images/ground_truth_augmented.txt"
txt_out = r"../data/reduced"

# Run the code with the paths set above
if data == 'JAAD':
    jaad_splitter = JAAD_splitter(gt_file, txt_out)
    #jaad_splitter.split_(jaad_splitter.data, 'scenes')
    jaad_splitter.split_with_ann_(jaad_splitter.data, 'scenes')
    #jaad_splitter.split_(jaad_splitter.data, 'instances')
    jaad_splitter.split_with_ann_(jaad_splitter.data, 'instances')
else:
    pie_splitter = PIE_splitter(gt_file, txt_out)
    pie_splitter.split_(pie_splitter.data, 'scenes')
    pie_splitter.split_(pie_splitter.data, 'instances')
