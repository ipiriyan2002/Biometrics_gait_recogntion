#Torch Imports
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.nn as nn
import torch
import torchvision.models as models

#Data handling Imports
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

#Custom and others
import matplotlib.pyplot as plt
import os, time, random, math, json
import cv2
import lib.config as config
from lib.dataset import *
from collections import OrderedDict

def load_dataset(json_file, label_encoder):
    with open(json_file, "r") as f:
        data = json.load(f)

    data = eval(data)
    X = dict(straight=[], side=[])
    Y = dict(straight=[], side=[])
    for _, v in data.items():
        #One hot encode
        id_ = v["id"]
        id_ = label_encoder.transform([id_])[0]
        side = "straight" if v["side"] == "straight" else "side"
        features  = v["features"]
        
        feature_values = []
        for k, v in features.items():
            feature_values += v if isinstance(v, list) else [v]

        X[side].append(feature_values)
        Y[side].append(id_)

    return X, Y

def getDevice(device):
    #Get device unless specified
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return device

def compute_json_dataset(seg_model, kp_model, path, file_name, id_map=None, device=None):

    dataset = ImageDataset(path, id_map=id_map)

    save_dict = {}

    for image_dict in dataset:
        img = image_dict["image"]
        key_features, side = extract_features(seg_model,kp_model, img, device=device, debug=False)

        save_dict[image_dict["path"]] = dict(
            id = image_dict["id"],
            side=side,
            features = key_features
        )
        
    with open(file_name, "w") as f:
        json.dump(str(save_dict), f)
    
#============= Load model =============#

def load_model(type, device=None):
    #Get device unless specified
    device = getDevice(device)

    #Load model with weights (DEFAULT) depending on model specfied
    if type in ["segmentation", "seg"]:
        model = torch.hub.load("pytorch/vision", model="deeplabv3_resnet50", 
                           weigths="DeepLabV3_ResNet50_Weights.DEFAULT", pretrained=True)
    elif type in ["keypoint", "kp", "keypointdetection"]:
        model = models.detection.keypointrcnn_resnet50_fpn(pretrained=True)

    model.to(device).eval()
    return model

#============= Feature extraction =============#

def extract_features(seg_model, kp_model, img, device=None, debug=False):
    #Get device unless specified
    device = getDevice(device)

    #Perform segmentation
    seg_out = perform_segmentation(seg_model, img,device=device)

    #Perform key point detection
    kp_out = perform_keypoint_detection(kp_model, seg_out, device=device)
    
    #Get the side the person is facing
    side = detect_side(kp_out["keypoints"]) 
    kp_out["keypoints"] = refine_kps(kp_out["keypoints"], side)
    
    #Get the height of the person with respect to the image
    height = kp_out["boxes"][3] - kp_out["boxes"][1]

    #Compute moments and hu moments for body
    moments, hu = compute_moments(seg_out)

    #Extract the face
    face_img = extract_face(seg_out, kp_out, side)

    #Compute moments and hu moments for face
    moments_face, hu_face = compute_moments(face_img)

    #Extract key features
    key_features = extract_key_features(kp_out["keypoints"], side)
    if not (side == "straight"):
        key_features["body_hu_moments"] = list(hu.flatten())
    key_features["face_hu_moments"] = list(hu_face.flatten())
    key_features["height"] = height

    if debug:
        return seg_out, kp_out, side, key_features
    
    return key_features, side


def calc_angle(point1, point2):
    return np.arctan2(point2[1] - point1[1], point2[0] - point1[0]) * 180 / math.pi

def extract_side_features(features, kps, side, fill_null=False):
    #Lengths
    features[f"{side}_shoudler_elbow_length"] = np.linalg.norm(kps[f"{side}_shoulder"][:2] - kps[f"{side}_elbow"][:2]) if not(fill_null) else 0
    features[f"{side}_elbow_wrist_length"] = np.linalg.norm(kps[f"{side}_elbow"][:2] - kps[f"{side}_wrist"][:2]) if not(fill_null) else 0
    features[f"{side}_hip_knee_length"] = np.linalg.norm(kps[f"{side}_hip"][:2] - kps[f"{side}_knee"][:2]) if not(fill_null) else 0 ##
    features[f"{side}_knee_ankle_length"] = np.linalg.norm(kps[f"{side}_knee"][:2] - kps[f"{side}_ankle"][:2]) if not(fill_null) else 0
    features[f"{side}_shoulder_hip_length"] = np.linalg.norm(kps[f"{side}_shoulder"][:2] - kps[f"{side}_hip"][:2]) if not(fill_null) else 0

    features[f"{side}_nose_ear_length"] = np.linalg.norm(kps[f"nose"][:2] - kps[f"{side}_ear"][:2]) if not(fill_null) else 0
    features[f"{side}_nose_eye_length"] = np.linalg.norm(kps[f"nose"][:2] - kps[f"{side}_eye"][:2]) if not(fill_null) else 0
    features[f"{side}_eye_ear_length"] = np.linalg.norm(kps[f"{side}_eye"][:2] - kps[f"{side}_ear"][:2]) if not(fill_null) else 0
    
    #Angles
    #features[f"{side}_shoudler_elbow_angle"] = calc_angle(kps[f"{side}_shoulder"][:2], kps[f"{side}_elbow"][:2]) if not(fill_null) else 0
    #features[f"{side}_elbow_wrist_angle"] = calc_angle(kps[f"{side}_elbow"][:2], kps[f"{side}_wrist"][:2]) if not(fill_null) else 0
    #features[f"{side}_hip_knee_angle"] = calc_angle(kps[f"{side}_hip"][:2], kps[f"{side}_knee"][:2]) if not(fill_null) else 0 
    #features[f"{side}_knee_ankle_angle"] = calc_angle(kps[f"{side}_knee"][:2], kps[f"{side}_ankle"][:2]) if not(fill_null) else 0 
    #features[f"{side}_shoulder_hip_angle"] = calc_angle(kps[f"{side}_shoulder"][:2], kps[f"{side}_hip"][:2]) if not(fill_null) else 0

    features[f"{side}_nose_ear_angle"] = calc_angle(kps[f"nose"][:2], kps[f"{side}_ear"][:2]) if not(fill_null) else 0
    features[f"{side}_nose_eye_angle"] = calc_angle(kps[f"nose"][:2], kps[f"{side}_eye"][:2]) if not(fill_null) else 0
    features[f"{side}_shoulder_nose_angle"] = calc_angle(kps[f"{side}_shoulder"][:2], kps[f"nose"][:2]) if not(fill_null) else 0##
    
    return features

def extract_straight_features(features, kps, fill_null=False):

    features["eye_width"] = np.linalg.norm(kps[f"right_eye"][:2] - kps[f"left_eye"][:2]) if not(fill_null) else 0
    features["face_width"] = np.linalg.norm(kps[f"right_ear"][:2] - kps[f"left_ear"][:2]) if not(fill_null) else 0
    features["shoulder_width"] = np.linalg.norm(kps[f"right_shoulder"][:2] - kps[f"left_shoulder"][:2]) if not(fill_null) else 0
    features["hip_width"] = np.linalg.norm(kps[f"right_hip"][:2] - kps[f"left_hip"][:2]) if not(fill_null) else 0

    #hip_mid = ((kps[f"right_hip"][:2] + kps[f"left_hip"][:2]) / 2  ) if not(fill_null) else 0
    #features["torso_length"] = np.linalg.norm(kps[f"neck"][:2] - hip_mid)  if not(fill_null) else 0
    return features
    
def extract_key_features(kps, side):
    features = OrderedDict()
    if side == "straight":
        features = extract_side_features(features, kps, "left")
        features = extract_side_features(features, kps, "right")
        features = extract_straight_features(features, kps)
    else:
        features = extract_side_features(features, kps, side)
        #opp_side = "right" if side=="left" else "left"
        #features = extract_side_features(features, kps, opp_side, fill_null=True)
        #features = extract_straight_features(features, kps, fill_null=True)
        #features["torso_length"] = np.linalg.norm(kps[f"neck"][:2] - kps[f"{side}_hip"][:2])

    features["neck_length"] = np.linalg.norm(kps["nose"][:2] - kps[f"chest"][:2])
    return features

def extract_face(seg_out, kp_out, side):
    #Get the facial image
    face_box = get_facebox(kp_out["boxes"], kp_out["keypoints"], side=="straight")

    #crop the face
    face_img = Image.fromarray(seg_out)
    face_img = np.array(face_img.crop(face_box))

    return face_img

def compute_moments(img, include_hu=True):
    # convert image to greyscale image
    grey_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
     
    # convert the greyscale image to binary image
    ret,thresh = cv2.threshold(grey_img,127,255,0)
    
    moments = cv2.moments(thresh)

    if include_hu:
        hu = cv2.HuMoments(moments)
        return moments, hu

    return moments

def detect_side(kps):
    if np.linalg.norm(kps["right_shoulder"][:2] - kps["left_shoulder"][:2]) < 100:
        return "left" if (kps["neck"][0] - kps["nose"][0] > 0) else "right"
    return "straight"

def get_facebox(box, kps, is_straight_img=True):
    neck_y = kps["neck"][1]
    if is_straight_img:
        return [kps["right_shoulder"][0], box[1], kps["left_shoulder"][0], neck_y]
    
    return [box[0], box[1], box[2], neck_y]

def refine_kps(kps, side):
    if side == "straight":
        return kps

    if side == "left":
        refined_kps = {k:v for k,v in kps.items() if "right" not in k}
    else:
        refined_kps = {k:v for k,v in kps.items() if "left" not in k}

    return refined_kps

#============= Key point recognition =============#

@torch.no_grad()
def perform_keypoint_detection(model, img, device=None):

    #Get device unless specified
    device = getDevice(device)

    #preprocess the image
    img_copy = img.copy()  #Keeping a copy of image to compute contour based center point
    img = config.kp_transformations(img).unsqueeze(0).to(device)

    #Get the output labels
    preds = model(img)[0]

    #If the number of preds is more than one person, then return the top one (best scored one)
    if len(preds["scores"]) > 1:
        best_score_idx = torch.argmax(preds["scores"])
    
        best_preds = {k:v[best_score_idx].cpu().numpy() for k,v in preds.items()}
    else:
        best_preds = {k:v[0].cpu().numpy() for k,v in preds.items()}

    best_preds["keypoints"] = assign_keypoint_names(best_preds["keypoints"])
    best_preds["keypoints"]  = compute_extra_keypoints(best_preds["keypoints"] , img_copy)

    return best_preds

def assign_keypoint_names(kps):
    kps_coco_names = config.COCO_KPS_NAMES

    return {
        kps_coco_names[idx] : v for idx, v in enumerate(kps)
    }

def compute_extra_keypoints(kps, img):
    moments = compute_moments(img, include_hu=False)
    
    #Calculate center point of person
    kps["center"] = np.array([
        moments["m10"] / moments["m00"],   #X coordinate
        moments["m01"] / moments["m00"],    #Y coordinate
        1.0
    ], dtype=np.float32)
    
    ls, rs, le, re, nose= kps['left_shoulder'], kps['right_shoulder'], kps['left_elbow'], kps['right_elbow'], kps["nose"]

    #Compute the neck coordinates
    kps["neck"] = np.array([
        (ls[0]+rs[0]+nose[0])/3,   #X coordinate
        (ls[1]+rs[1]+nose[1])/3,    #Y coordinate
        1.0
    ], dtype=np.float32)

    #Compute the chest coordinates
    kps["chest"] = np.array([
        (ls[0]+rs[0]+le[0]+re[0])/4,   #X coordinate 
        (ls[1]+rs[1]+le[1]+re[1])/4,    #Y coordinate
        1.0
    ],dtype=np.float32)

    return kps
    

#============= Semantic segmentation for background removal =============#

@torch.no_grad()
def perform_segmentation(model, img, device=None):

    #Get device unless specified
    device = getDevice(device)

    #Preprocess the image
    img_copy = img.copy()
    img = config.segmentation_transformations(img).unsqueeze(0).to(device)

    #Get the output labels
    labels = model(img)

    #Get the actual labels
    labels = labels["out"][0].argmax(0)
    labels = labels.cpu().numpy()

    #Define the mask such that it outlines the background (in deeplabv3 model the 0th identity is for background)
    mask = labels == 0
    
    #Setting image background to a monotonic black
    img_copy[mask] = 0

    #Make a green screen mask (to remove any extra green layer left post segmentation) 
    green_mask = (img_copy[:, :, 1] > 100) & (img_copy[:, :, 0] < 100) & (img_copy[:, :, 2] < 100)
    img_copy[green_mask] = 0

    return img_copy

#============= Plotting =============#

def getDistances(train_X, train_Y, test_X, test_Y):

    intra_class_distances = []
    inter_class_distances = []

    distances = pairwise_distances(test_X, train_X, metric="euclidean")

    for i in range(len(train_Y)):
        for j in range(len(test_Y)):
            if train_Y[i] == test_Y[j]:
                intra_class_distances.append(distances[j,i])
            else:
                inter_class_distances.append(distances[j,i])

    intra_class_distances, inter_class_distances = np.array(intra_class_distances), np.array(inter_class_distances)

    return intra_class_distances, inter_class_distances

def plot_intra_inter_histograms(train_X, train_Y, test_X, test_Y, save=None):

    intra_class_distances, inter_class_distances = getDistances(train_X, train_Y, test_X, test_Y)
    
    plt.figure(figsize=(8,6))
    intra_weights = np.empty(intra_class_distances.shape)
    intra_weights.fill(1/intra_class_distances.shape[0])
    inter_weights = np.empty(inter_class_distances.shape)
    inter_weights.fill(1/inter_class_distances.shape[0])
    plt.hist(intra_class_distances, bins=30, alpha=0.7, label="Intra-Class", weights=intra_weights)
    plt.hist(inter_class_distances, bins=30, alpha=0.7, label="Inter-Class", weights=inter_weights)
    plt.legend()
    plt.tight_layout()

    if save:
        plt.savefig(save)
    plt.show()
def key_point_image(seg_model, kp_model, img, device=None, save=None):
    #Get device unless specified
    device = getDevice(device)

    #Perform segmentation
    seg_out = perform_segmentation(seg_model, img,device=device)

    #Perform key point detection
    kp_out = perform_keypoint_detection(kp_model, seg_out, device=device)
    
    #Get the side the person is facing
    side = detect_side(kp_out["keypoints"]) 
    kp_out["keypoints"] = refine_kps(kp_out["keypoints"], side)

    connections = config.CONNECTIONS

    keypoints = kp_out["keypoints"]
    boxes = kp_out["boxes"]
    img_copy = img.copy()
    for kp_name , kp in keypoints.items():
        color = (255, 0, 0) if not(kp_name == "center") else (0,0,255)
        cv2.circle(img_copy, (int(kp[0]), int(kp[1])), 12, color, -1, cv2.LINE_AA)

    for idx, (c1, c2) in enumerate(connections):
        if c1 in keypoints and c2 in keypoints:
            kp1 = keypoints[c1][:2]
            kp2 = keypoints[c2][:2]
            color = config.CONNECTION_COLORS[idx]
            
            cv2.line(img_copy, (int(kp1[0]), int(kp1[1])), (int(kp2[0]), int(kp2[1])), color, 5)

    img_copy = img_copy[int(boxes[1]):int(boxes[3]), int(boxes[0]):int(boxes[2])]
    if save:
        cv2.imwrite(save, cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR))
    
    return img_copy