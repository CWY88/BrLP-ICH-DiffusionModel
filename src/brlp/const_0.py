import numpy as np


SYNTHSEG_CODEMAP = {
    0:  "background",
    1:  "hematoma"
}


COARSE_REGIONS = [
    "hematoma"
]

CONDITIONING_VARIABLES = [
    "age", 
    "sex",
    "diagnosis",
    "hematoma",
    "intraventricular",
    "hematoma_expansion",
    "midline_shift",
    "he_location"
]

CONDITIONING_REGIONS = [
    "sex",
    "hematoma",
    "intraventricular",
    "hematoma_expansion",
    "midline_shift",
    "he_location"
]

# choosen resolution
RESOLUTION = 1.5                                

# shape of the MNI152 (1mm^3) template
# INPUT_SHAPE_1mm = (182, 218, 182)

# resampling the MNI152 to (1.5mm^3)
INPUT_SHAPE_1p5mm = (160, 160, 96)

# Adjusting the dimensions to be divisible by 8 (2^3 where 3 are the downsampling layers of the AE)
INPUT_SHAPE_AE = (160, 160, 96)

# Latent shape of the autoencoder 
LATENT_SHAPE_AE = (3, 20, 20, 12)

# Adjusting the latent space (with constant padding) to be divisible by 4 (2^2 where 2 are the downsampling layers of U-Net)
LATENT_SHAPE_DM = (3, 20, 20, 12)

# Affine matrix for MNI space resampled to 1.5mm^3
MNI152_1P5MM_AFFINE = np.array([         
    [ -1.5, 0,    0,    90   ],
    [ 0,    1.5,  0,    -126 ],
    [ 0,    0,    1.5,  -72  ],
    [ 0,    0,     0,   1    ]
])

AGE_MIN, AGE_MAX, AGE_DELTA = 0, 100, 100
SEX_MIN, SEX_MAX, SEX_DELTA = 0, 1, 1
DIA_MIN, DIA_MAX, DIA_DELTA = 0, 1, 1
IV_MIN, IV_MAX, IV_DELTA = 0, 1, 1
HE_MIN, HE_MAX, HE_DELTA = 0, 1, 1
HEL_MIN, HEL_MAX, HEL_DELTA = 1, 3, 2
MLS_MIN, MLS_MAX, MLS_DELTA = 0, 8, 8