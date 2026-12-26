"""Shared raw holistic sampling for the contextual recognition branch."""
import cv2
import numpy as np
from sign_language.inference.feature_processor import FeatureProcessor
from sign_language.preprocessing.video_preprocessor import resize_and_pad

STEPS=16


def holistic(frames, variation=0):
    processor=FeatureProcessor(sequence_length=STEPS)
    try:
        for i in np.linspace(0,len(frames)-1,STEPS).round().astype(int):
            frame=resize_and_pad(frames[i])
            if variation:
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                # Blend the per-frame foreground with an altered background.
                if not hasattr(processor,"segmenter"):
                    import mediapipe as mp
                    processor.segmenter=mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
                alpha=processor.segmenter.process(rgb).segmentation_mask[...,None]
                background=cv2.GaussianBlur(frame,(21,21),7)*.45+np.array([28,45,8])
                frame=np.clip(alpha*frame+(1-alpha)*background,0,255).astype(np.uint8)
                frame=cv2.convertScaleAbs(frame,alpha=.75 if variation==1 else 1.15,beta=5)
            processor.process_frame(frame)
        return np.stack(processor.sequence)
    finally:
        if hasattr(processor,"segmenter"):
            processor.segmenter.close()
        processor.close()
