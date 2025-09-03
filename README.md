# Safety-Detection-YOLOv8  
**Real-time PPE Detection for Workplace Safety using YOLOv8**

## 🚀 Overview  
Safety-Detection-YOLOv8 is a real-time computer vision project that identifies essential personal protective equipment (PPE)—such as hardhats, masks, safety vests, gloves, and more—using the powerful YOLOv8 model. It helps ensure workplace safety by detecting compliance (PPE worn) and non-compliance (PPE missing).

##  Features  
- **Fast & Accurate Detection** — Powered by YOLOv8 for rapid real-time performance.  
- **Compliance Classification** — Differentiates between compliant vs. non-compliant usage.  
- **Easy to Extend** — Simply update class names and retrain to add or modify detected items.  
- **Ready-to-Use Weights** — Comes with pre-trained `ppe.pt` model for immediate deployment.

##  Getting Started  

### Prerequisites  
- Python **3.6+**  
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

### Installation  
```bash
git clone https://github.com/VethikaV/Safety-Detection-YOLOv8.git
cd Safety-Detection-YOLOv8
pip install -r requirements.txt
