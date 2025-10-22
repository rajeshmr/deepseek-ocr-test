# technical_image_analyzer.py
from transformers import AutoModel, AutoTokenizer
import torch
import os
from PIL import Image
import warnings
import json

# Suppress warnings
warnings.filterwarnings("ignore", message=".*flash_attn.*")

def load_deepseek_ocr():
    """Load DeepSeek-OCR model for technical analysis"""
    
    print("🔧 Loading DeepSeek-OCR for Technical Image Analysis...")
    
    model_name = 'deepseek-ai/DeepSeek-OCR'
    
    # Device setup
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float16
        print("✅ Using MPS (Apple Silicon GPU)")
    else:
        device = torch.device("cpu")
        dtype = torch.float32
        print("✅ Using CPU")
    
    try:
        # Load tokenizer
        print("📝 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        
        # Load model with Mac-compatible settings
        print("🤖 Loading model...")
        
        try:
            model = AutoModel.from_pretrained(
                model_name,
                attn_implementation="eager",
                torch_dtype=dtype,
                trust_remote_code=True,
                use_safetensors=True
            )
        except:
            model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
                use_safetensors=True
            )
        
        model = model.eval().to(device)
        print(f"🎉 Model loaded successfully on {device}")
        return model, tokenizer, device
        
    except Exception as e:
        print(f"💥 Failed to load model: {e}")
        return None, None, None

def analyze_technical_image(model, tokenizer, device, image_path, analysis_type="comprehensive"):
    """
    Analyze technical images with different prompt strategies
    """
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return None
    
    # Different analysis prompts for technical content
    prompts = {
        "comprehensive": "<image>\n<|grounding|>Analyze this technical diagram. Extract all text, measurements, angles, annotations, and describe the technical elements shown. Convert to detailed markdown format.",
        
        "measurements": "<image>\nExtract all numerical measurements, angles, distances, and technical annotations from this image. List each measurement with its label.",
        
        "text_only": "<image>\nExtract all visible text, labels, and annotations from this technical diagram.",
        
        "markdown": "<image>\n<|grounding|>Convert this technical diagram to markdown, preserving all measurements, annotations, and structural information.",
        
        "detailed_analysis": "<image>\nProvide a detailed technical analysis of this image including: 1) All visible text and labels, 2) All measurements and angles, 3) Technical annotations, 4) Geometric elements, 5) Overall structure and layout."
    }
    
    prompt = prompts.get(analysis_type, prompts["comprehensive"])
    
    try:
        print(f"🔍 Analyzing image: {os.path.basename(image_path)}")
        print(f"📋 Analysis type: {analysis_type}")
        print("⏳ Processing... (this may take 1-2 minutes)")
        
        # Create output directory
        output_dir = f"./analysis_results_{analysis_type}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Run analysis with settings optimized for technical diagrams
        result = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path=output_dir,
            base_size=1024,        # Higher resolution for technical details
            image_size=1024,       # Higher resolution for technical details
            crop_mode=False,       # Don't crop technical diagrams
            save_results=True,
            test_compress=False    # Don't compress to preserve technical details
        )
        
        print("✅ Analysis completed!")
        print(f"📁 Results saved to: {output_dir}")
        
        return result, output_dir
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        return None, None

def run_multiple_analyses(model, tokenizer, device, image_path):
    """Run multiple types of analysis on the same image"""
    
    print("🔬 Running comprehensive technical analysis...")
    
    analysis_types = [
        "comprehensive",
        "measurements", 
        "detailed_analysis"
    ]
    
    results = {}
    
    for analysis_type in analysis_types:
        print(f"\n--- Running {analysis_type} analysis ---")
        result, output_dir = analyze_technical_image(
            model, tokenizer, device, image_path, analysis_type
        )
        
        if result:
            results[analysis_type] = {
                "result": result,
                "output_dir": output_dir
            }
            print(f"✅ {analysis_type} analysis completed")
        else:
            print(f"❌ {analysis_type} analysis failed")
    
    return results

def main():
    print("=== Technical Image Analysis with DeepSeek-OCR ===\n")
    
    # Load model
    model, tokenizer, device = load_deepseek_ocr()
    
    if model is None:
        print("❌ Setup failed. Please check the error messages above.")
        return
    
    print("\n🎉 Model loaded successfully!")
    
    # Analyze your motorcycle lean angle image
    image_path = "motorcycle_lean_angle.jpg"  # Update this to your image filename
    
    if not os.path.exists(image_path):
        print(f"\n📸 Please save your motorcycle lean angle image as: {image_path}")
        print("Then run this script again.")
        
        # Show available image files in current directory
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in image_extensions)]
        
        if image_files:
            print("\n📂 Found these image files in current directory:")
            for i, img_file in enumerate(image_files, 1):
                print(f"  {i}. {img_file}")
            print(f"\nYou can rename one of these to '{image_path}' or update the image_path variable.")
        
        return
    
    print(f"🏍️  Analyzing motorcycle lean angle diagram: {image_path}")
    
    # Run comprehensive analysis
    results = run_multiple_analyses(model, tokenizer, device, image_path)
    
    if results:
        print("\n📊 Analysis Summary:")
        for analysis_type, data in results.items():
            print(f"✅ {analysis_type}: Results saved to {data['output_dir']}")
        
        print("\n📋 The analysis should extract:")
        print("• All angle measurements and annotations")
        print("• Speed indicators and technical labels") 
        print("• Geometric analysis lines and markers")
        print("• Technical terminology and descriptions")
        print("• Coordinate system and reference points")
    else:
        print("❌ No successful analyses completed")

if __name__ == "__main__":
    main()