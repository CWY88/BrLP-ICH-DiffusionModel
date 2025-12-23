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
    "he_location",

    # ===== 新增病史变量 (10个，均为二分类 0/1) =====
    "headache",                 # 索引 8: 头痛
    "vomiting",                 # 索引 9: 呕吐
    "coma",                     # 索引 10: 昏迷
    "history_ich",              # 索引 11: 脑出血病史
    "history_stroke",           # 索引 12: 中风病史
    "history_hypertension",     # 索引 13: 高血压病史
    "history_diabetes",         # 索引 14: 糖尿病病史
    "history_hyperlipidemia",   # 索引 15: 高脂血症病史
    "history_chd",              # 索引 16: 冠心病病史
    "history_heart_failure",    # 索引 17: 心力衰竭病史
    "history_arrhythmia",       # 索引 18: 心律失常病史
    "anticoagulant",            # 索引 19: 抗凝药物使用
    "antiplatelet",             # 索引 20: 抗血小板药物使用
]

# --- Modified: Added conditioning weights ---
CONDITION_WEIGHTS = [
    1.0,  # age (索引 0)
    1.0,  # sex (索引 1)
    1.0,  # diagnosis (索引 2)
    1.0,  # hematoma (索引 3)
    2.0,  # intraventricular (索引 4) 加权
    2.0,  # hematoma_expansion (索引 5) 加权
    2.0,  # midline_shift (索引 6) 加权
    2.0,  # he_location (索引 7) s加权
    1.0,  # headache (索引 8)
    1.0,  # vomiting (索引 9)
    1.0,  # coma (索引 10)
    1.0,  # history_ich (索引 11)
    1.0,  # history_stroke (索引 12)
    1.0,  # history_hypertension (索引 13)
    1.0,  # history_diabetes (索引 14)
    1.0,  # history_hyperlipidemia (索引 15)
    1.0,  # history_chd (索引 16)
    1.0,  # history_heart_failure (索引 17)
    1.0,  # history_arrhythmia (索引 18)
    1.0,  # anticoagulant (索引 19)
    1.0,  # antiplatelet (索引 20)
]
# ----------------------------------------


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

AGE_MIN, AGE_MAX, AGE_DELTA = 21, 93, 72
SEX_MIN, SEX_MAX, SEX_DELTA = 0, 1, 1
DIA_MIN, DIA_MAX, DIA_DELTA = 0, 1, 1
IV_MIN, IV_MAX, IV_DELTA = 0, 1, 1
HE_MIN, HE_MAX, HE_DELTA = 0, 1, 1
HEL_MIN, HEL_MAX, HEL_DELTA = 1, 3, 2
MLS_MIN, MLS_MAX, MLS_DELTA = 0, 8, 8

# ===== 新增病史类变量的归一化参数（所有均为二分类 0/1） =====
# Headache duration in hours 
HEADACHE_MIN, HEADACHE_MAX, HEADACHE_DELTA = 0, 1, 1

# Vomiting duration in hours
VOMITING_MIN, VOMITING_MAX, VOMITING_DELTA = 0, 1, 1

# Coma duration in hours 
COMA_MIN, COMA_MAX, COMA_DELTA = 0, 1, 1

# ICH (Intracerebral Hemorrhage) history
HISTORY_ICH_MIN, HISTORY_ICH_MAX, HISTORY_ICH_DELTA = 0, 1, 1

# Stroke history
HISTORY_STROKE_MIN, HISTORY_STROKE_MAX, HISTORY_STROKE_DELTA = 0, 1, 1

# Hypertension history
HISTORY_HYPERTENSION_MIN, HISTORY_HYPERTENSION_MAX, HISTORY_HYPERTENSION_DELTA = 0, 1, 1

# Diabetes history
HISTORY_DIABETES_MIN, HISTORY_DIABETES_MAX, HISTORY_DIABETES_DELTA = 0, 1, 1

# Hyperlipidemia history
HISTORY_HYPERLIPIDEMIA_MIN, HISTORY_HYPERLIPIDEMIA_MAX, HISTORY_HYPERLIPIDEMIA_DELTA = 0, 1, 1

# Coronary Heart Disease (CHD) history
HISTORY_CHD_MIN, HISTORY_CHD_MAX, HISTORY_CHD_DELTA = 0, 1, 1

# Heart Failure history
HISTORY_HEART_FAILURE_MIN, HISTORY_HEART_FAILURE_MAX, HISTORY_HEART_FAILURE_DELTA = 0, 1, 1

# Arrhythmia history
HISTORY_ARRHYTHMIA_MIN, HISTORY_ARRHYTHMIA_MAX, HISTORY_ARRHYTHMIA_DELTA = 0, 1, 1

# Anticoagulant medication usage
ANTICOAGULANT_MIN, ANTICOAGULANT_MAX, ANTICOAGULANT_DELTA = 0, 1, 1

# Antiplatelet medication usage
ANTIPLATELET_MIN, ANTIPLATELET_MAX, ANTIPLATELET_DELTA = 0, 1, 1