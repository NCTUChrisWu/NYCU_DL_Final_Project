import torch
import torch.nn.functional as F
import numpy as np
import lpips
from torchvision import transforms
#from torchmetrics.multimodal.clip_score import CLIPScore
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

class StrategyCEvaluator:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float32):
        self.device = device
        self.dtype = dtype
        
        # CLIP Score 
        #self.clip_metric = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16").to(self.device)
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
        # LPIPS 
        #self.lpips_metric = lpips.LPIPS(net='vgg').to(self.device)
        self.lpips_metric = lpips.LPIPS(net='vgg', spatial=True).to(self.device)
        self.lpips_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def calc_clip_score(self, gen_img_pil, text_prompt):
        """傳入生成出來的 PIL Image 與 prompt"""
        inputs = self.clip_processor(text=[text_prompt], images=gen_img_pil, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
    
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            # logits_per_image 就是 CLIP Score (Cosine Similarity * logit_scale)
            score = outputs.logits_per_image[0][0]
        
        return max(score.item(), 0.0)

    def calc_edit_region_iou(self, orig_img_pil, gen_img_pil, bbox, diff_threshold=30):
        """
        傳入推論時使用的原圖、生成圖與當前 bbox 座標
        bbox 格式同 infer_strategy_c.py: (x1, y1, x2, y2)
        """
        orig_img = np.array(orig_img_pil).astype(np.float32)
        gen_img = np.array(gen_img_pil).astype(np.float32)
        width, height = orig_img_pil.size
        
        target_mask = np.zeros((height, width), dtype=bool)
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            target_mask[y1:y2, x1:x2] = True
            
        diff = np.abs(gen_img - orig_img).mean(axis=2)
        actual_edit_mask = diff > diff_threshold
        
        intersection = np.logical_and(target_mask, actual_edit_mask).sum()
        union = np.logical_or(target_mask, actual_edit_mask).sum()
        
        return intersection / union if union > 0 else 0.0

    def calc_masked_lpips(self, orig_img_pil, gen_img_pil, bbox):
        """
        Inside LPIPS: 評估 bbox 內部 (原圖與生成圖)
        Outside LPIPS: 評估 bbox 外部背景是否有被破壞
        """
        width, height = orig_img_pil.size
        
        tensor_orig = self.lpips_transform(orig_img_pil).unsqueeze(0).to(self.device)
        tensor_gen = self.lpips_transform(gen_img_pil).unsqueeze(0).to(self.device)
        
        mask_tensor = torch.zeros(1, 1, height, width, dtype=torch.float32, device=self.device)
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            mask_tensor[:, :, y1:y2, x1:x2] = 1.0
            
        with torch.no_grad():
            # spatial=True 取得差異特徵圖
            #lpips_map = self.lpips_metric(tensor_orig, tensor_gen, spatial=True)
            lpips_map = self.lpips_metric(tensor_orig, tensor_gen)
            
        # LPIPS 特徵圖尺寸與原圖不同，需要插值對齊
        mask_resized = F.interpolate(mask_tensor, size=lpips_map.shape[2:], mode='bilinear', align_corners=False)
        outside_mask = 1.0 - mask_resized
        
        # 避免分母為 0 的保護機制
        inside_area = mask_resized.sum() + 1e-8
        outside_area = outside_mask.sum() + 1e-8
        
        inside_lpips = (lpips_map * mask_resized).sum() / inside_area
        outside_lpips = (lpips_map * outside_mask).sum() / outside_area
        
        return inside_lpips.item(), outside_lpips.item()

    def evaluate_all(self, orig_img_pil, gen_img_pil, bbox, prompt):
        """一次回傳所有指標的字典"""
        clip_score = self.calc_clip_score(gen_img_pil, prompt)
        iou = self.calc_edit_region_iou(orig_img_pil, gen_img_pil, bbox)
        inside_lpips, outside_lpips = self.calc_masked_lpips(orig_img_pil, gen_img_pil, bbox)
        
        return {
            "CLIP_Score": clip_score,
            "Edit_IoU": iou,
            "Inside_LPIPS": inside_lpips,
            "Outside_LPIPS": outside_lpips
        }
