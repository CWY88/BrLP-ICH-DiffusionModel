#1/bin/bash

input_folder="/data/HCHA-CerebralHemorrhage/ICH/ICHdata/rsna/rsna-intracranial-hemorrhage-detection/stage_2_train_nifti_files/"
output_folder="/data/HCHA-CerebralHemorrhage/ICH/ICHdata/rsna/rsna-intracranial-hemorrhage-detection/stage_2_train_nifti_files_bet/"

mkdir -p "$output_folder"

for nii_file in "$input_folder"/*.nii.gz; do
        filename=$(basename -- "$nii_file")
        filename_noext="${filename%.nii.gz}"

        bet2 "$nii_file" "$output_folder/${filename_noext}_brain" -o -m

        if [ $? -ne 0 ]; then
                echo "Error processing file: $nii_file"
        else
                echo "Processed file: $nii_file"
        fi
done

echo "Processing completed."

