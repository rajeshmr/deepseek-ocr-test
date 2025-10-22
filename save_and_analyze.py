# save_and_analyze.py
import os
import shutil
from pathlib import Path

def save_uploaded_image():
    """Save the uploaded motorcycle image for analysis"""
    
    # The image you uploaded should be accessible via window.fs.readFile
    # Let's create a simple script to handle this
    
    print("🏍️  Setting up motorcycle lean angle analysis...")
    
    # Create a directory for the analysis
    analysis_dir = Path("motorcycle_analysis")
    analysis_dir.mkdir(exist_ok=True)
    
    print(f"📁 Created analysis directory: {analysis_dir}")
    
    # Instructions for the user
    print("\n📋 Setup Instructions:")
    print("1. Save your motorcycle lean angle image as 'motorcycle_lean_angle.jpg'")
    print("2. Place it in the current directory")
    print("3. Run the technical analysis script")
    
    # Check for existing image files
    current_dir = Path(".")
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    image_files = [f for f in current_dir.iterdir() if f.suffix.lower() in image_extensions]
    
    if image_files:
        print(f"\n📸 Found {len(image_files)} image file(s) in current directory:")
        for i, img_file in enumerate(image_files, 1):
            print(f"  {i}. {img_file.name}")
        
        # If there's only one image, offer to use it
        if len(image_files) == 1:
            img_file = image_files[0]
            target_name = "motorcycle_lean_angle.jpg"
            
            if img_file.name != target_name:
                response = input(f"\nUse '{img_file.name}' for analysis? (y/n): ").lower().strip()
                if response in ['y', 'yes']:
                    shutil.copy2(img_file, target_name)
                    print(f"✅ Copied '{img_file.name}' to '{target_name}'")
                    return target_name
    
    return None

def run_analysis_pipeline():
    """Complete analysis pipeline"""
    
    # Save/prepare the image
    image_file = save_uploaded_image()
    
    if not image_file:
        image_file = "motorcycle_lean_angle.jpg"
    
    print(f"\n🔧 Starting technical analysis of: {image_file}")
    
    # Check if the image exists
    if not os.path.exists(image_file):
        print(f"❌ Image file '{image_file}' not found.")
        print("\n💡 To proceed:")
        print(f"1. Save your motorcycle image as '{image_file}'")
        print("2. Run this script again")
        return
    
    # Import and run the analysis
    try:
        from technical_image_analyzer import load_deepseek_ocr, run_multiple_analyses
        
        print("🤖 Loading DeepSeek-OCR model...")
        model, tokenizer, device = load_deepseek_ocr()
        
        if model is None:
            print("❌ Failed to load model")
            return
        
        print("🔍 Running comprehensive analysis...")
        results = run_multiple_analyses(model, tokenizer, device, image_file)
        
        if results:
            print("\n🎉 Analysis completed successfully!")
            print("\n📊 What was extracted:")
            print("• Lean angle measurements and annotations")
            print("• Speed indicators and technical labels")
            print("• Geometric analysis lines and vectors")
            print("• Technical terminology (CG, mg, etc.)")
            print("• Coordinate references and markers")
            
            print(f"\n📁 Check the generated folders for detailed results:")
            for analysis_type, data in results.items():
                print(f"  • {data['output_dir']}")
        else:
            print("❌ Analysis failed - check error messages above")
            
    except ImportError:
        print("❌ Could not import analysis modules")
        print("💡 Make sure you've run the technical_image_analyzer.py script first")

if __name__ == "__main__":
    print("=== Motorcycle Lean Angle Analysis Setup ===\n")
    run_analysis_pipeline()