import csv

# Start by opening the original file for reading
with open('pre_zinc/zinc_ori.csv', 'r') as infile:
    # Read all rows of data
    lines = infile.readlines()

# Create a new file to write
with open('dataset/zinc/raw/zinc.csv', 'w') as outfile:
    # Write the first line header
    outfile.write(lines[0])
    
    # Merge the remaining rows in pairs
    for i in range(1, len(lines), 2):
        # Remove the new line character and merge the two lines, then add the new line character and write to the new file
        merged_line = lines[i].strip() + lines[i+1] if i+1 < len(lines) else lines[i]
        outfile.write(merged_line)

