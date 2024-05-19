
import torchvision.transforms as transforms

#============== Haspmaps and lists ==============#

IDS = ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010', '011', 
       '050', '051', '052', '053', '054', '055', '056', '057', '058', '059', '060',
       '061', '062', '063', '064', '065', '066', '067', '068', '069', '070', '071',
       '072', '073', '074', '075', '076', '077', '078', '079', '080', '081', '082']

TEST_IMAGE_TRAIN_IDS = {
    "DSC00165":"021z001ps",
    "DSC00166":"021z001pf",
    "DSC00167":"021z002ps",
    "DSC00168":"021z002pf",
    "DSC00169":"021z003ps",
    "DSC00170":"021z003pf",
    "DSC00171":"021z004ps",
    "DSC00172":"021z004pf",
    "DSC00173":"021z005ps",
    "DSC00174":"021z005pf",
    "DSC00175":"021z006ps",
    "DSC00176":"021z006pf",
    "DSC00177":"021z007ps",
    "DSC00178":"021z007pf",
    "DSC00179":"021z008ps",
    "DSC00180":"021z008pf",
    "DSC00181":"021z009ps",
    "DSC00182":"021z009pf",
    "DSC00183":"021z010ps",
    "DSC00184":"021z010pf",
    "DSC00185":"024z011pf",
    "DSC00186":"024z011ps"
}

COCO_KPS_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

CONNECTIONS = [
    ("left_shoulder", "neck"), ("right_shoulder", "neck"), ("neck", "nose"), #Neck connections
    ("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear"),   #Face connections
    ("left_shoulder", "chest"), ("right_shoulder", "chest"), ("chest", "left_hip"), ("chest", "right_hip"), #Chest connections
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), #Left upper side
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), #Right upper side
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"), #Left lower side
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"), #Right lower side
]

CONNECTION_COLORS = [
    (255, 0, 0), (255, 0, 0), (255, 0, 0),#Neck connections
    (0, 0, 255), (0, 0, 255), (0, 0, 255), (0, 0, 255), #Face connections
    (0, 255, 0), (0, 255, 0), (0, 255, 0), (0, 255, 0), #Chest connections
    (255, 0, 0), (255, 0, 0), #Left upper side
    (255, 0, 0), (255, 0, 0), #Right upper side
    (255, 0, 0), (255, 0, 0), #Left lower side
    (255, 0, 0), (255, 0, 0) #Right lower side
]

#============== Transformations ==============#

segmentation_transformations = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.485, 0.456, 0.406], std  = [0.229, 0.224, 0.225])
])

kp_transformations = transforms.Compose([
    transforms.ToTensor(),
])
