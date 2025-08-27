#!/usr/bin/env python3
"""
Main script for Legal Dataset Preparation Pipeline
"""
import os
import sys
import argparse
from pathlib import Path

# Add components to path
sys.path.append(str(Path(__file__).parent))

from dataset_preparation.config.settings import RAW_DATA_DIR
from dataset_preparation.pipeline.dataset_pipeline import DatasetPipeline
from dataset_preparation.utils.file_utils import get_law_name_from_path

def get_law_files(data_dir: str = None) -> list:
    """Get all PDF law files from the data directory"""
    if data_dir is None:
        data_dir = RAW_DATA_DIR
    
    law_files = []
    if os.path.exists(data_dir):
        for file in os.listdir(data_dir):
            if file.lower().endswith('.pdf'):
                law_files.append(os.path.join(data_dir, file))
    
    return law_files

def run_dataset_conversion():
    """Run the dataset conversion script with proper path setup"""
    try:
        # Add the project root to Python path to resolve imports
        project_root = Path(__file__).parent
        sys.path.insert(0, str(project_root))
        
        # Now import and run the conversion
        from fine_tuning.scripts.convert_dataset import load_and_convert
        from fine_tuning.configs.settings import get_dataset_paths
        from sklearn.model_selection import train_test_split
        import json
        
        print("🚀 Starting dataset conversion with vector DB context retrieval...")
        
        # Get configuration
        dataset_paths = get_dataset_paths()
        
        # Ensure output directory exists
        dataset_paths["output_dir"].mkdir(parents=True, exist_ok=True)
        
        all_data = load_and_convert()

        print(f"\n📊 Total examples processed: {len(all_data)}")

        # Train/val split using configuration
        test_split_ratio = 0.1
        random_seed = 42
        
        train_data, val_data = train_test_split(
            all_data, 
            test_size=test_split_ratio, 
            random_state=random_seed
        )

        # Save to JSONL
        with open(dataset_paths["train_file"], "w", encoding="utf-8") as f:
            for item in train_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        with open(dataset_paths["val_file"], "w", encoding="utf-8") as f:
            for item in val_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"✅ Saved {len(train_data)} training samples to {dataset_paths['train_file']}")
        print(f"✅ Saved {len(val_data)} validation samples to {dataset_paths['val_file']}")
        print(f"📁 Output directory: {dataset_paths['output_dir']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Dataset conversion failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function to run the pipeline"""
    parser = argparse.ArgumentParser(description="Legal Dataset Preparation Pipeline")
    parser.add_argument(
        "--laws", 
        nargs="+", 
        help="Paths to law PDF files to process"
    )
    parser.add_argument(
        "--data-dir", 
        default=None,
        help="Directory containing law PDF files (default: data/raw)"
    )
    parser.add_argument(
        "--start-from", 
        default="extractor",
        choices=["extractor", "qna_generator", "verifier", "paraphraser"],
        help="Start pipeline from specific agent (default: extractor)"
    )
    parser.add_argument(
        "--reset-db", 
        action="store_true",
        help="Reset vector database before processing"
    )
    parser.add_argument(
        "--vector-db-path", 
        default=None,
        help="Path to vector database (default: data/vector_db)"
    )
    parser.add_argument(
        "--list-laws", 
        action="store_true",
        help="List available law files and exit"
    )
    parser.add_argument(
        "--status", 
        help="Check processing status for a specific law"
    )
    parser.add_argument(
        "--update-vector-db", 
        action="store_true",
        help="Update vector database from extractor files"
    )
    parser.add_argument(
        "--reset-vector-db", 
        action="store_true",
        help="Reset vector database before updating (use with --update-vector-db)"
    )
    parser.add_argument(
        "--specific-laws", 
        nargs="+",
        help="Specific laws to update in vector database (use with --update-vector-db)"
    )
    parser.add_argument(
        "--selective-update", 
        action="store_true",
        help="Selectively update specific laws by deleting existing sections first (use with --specific-laws)"
    )
    parser.add_argument(
        "--list-extractor-files", 
        action="store_true",
        help="List available extractor files for vector database updates"
    )
    parser.add_argument(
        "--convert-dataset", 
        action="store_true",
        help="Convert processed dataset to training format with vector DB context retrieval"
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Run fine-tuning flow with interactive model selection (numeric)"
    )
    
    args = parser.parse_args()
    
    # Fine-tuning entry point
    if args.fine_tune:
        import runpy

        options = {
            "1": "mistral_7b",
            "2": "llama3_8b",
            "3": "gpt_oss_20b",
        }

        print("Select model for fine-tuning:")
        print("  1) mistral_7b")
        print("  2) llama3_8b")
        print("  3) gpt_oss_20b")
        choice = input("Enter the number (1-3): ").strip()

        if choice not in options:
            print("❌ Invalid selection. Please run again and choose 1, 2, or 3.")
            return 1

        selected_model = options[choice]
        os.environ["FINE_TUNE_MODEL"] = selected_model
        print(f"✅ Selected model: {selected_model}")
        print("🚀 Launching fine-tuning script...\n")

        # Execute the training script in-process so imports resolve correctly
        runpy.run_path(str(Path(__file__).parent / "fine_tuning" / "scripts" / "train.py"), run_name="__main__")
        return 0

    # Convert dataset
    if args.convert_dataset:
        success = run_dataset_conversion()
        return 0 if success else 1
    
    # List available laws
    if args.list_laws:
        law_files = get_law_files(args.data_dir)
        if law_files:
            print("Available law files:")
            for law_file in law_files:
                law_name = get_law_name_from_path(law_file)
                print(f"  - {law_name}: {law_file}")
        else:
            print("No PDF files found in data directory")
        return
    
    # List available extractor files
    if args.list_extractor_files:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        extractor_files = pipeline.list_extractor_files()
        if extractor_files:
            print("Available extractor files for vector database updates:")
            for law_name in extractor_files:
                print(f"  - {law_name}")
        else:
            print("No extractor files found")
        return
    
    # Check status
    if args.status:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        status = pipeline.get_pipeline_status(args.status)
        print(f"Processing status for {args.status}:")
        for step, completed in status.items():
            if step != "law_name":
                print(f"  {step}: {'✅' if completed else '❌'}")
        return
    
    # Update vector database
    if args.update_vector_db:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        
        if args.selective_update and args.specific_laws:
            # Selective update - delete existing sections first
            result = pipeline.update_specific_laws_in_vector_db(
                law_names=args.specific_laws,
                reset_db=args.reset_vector_db
            )
        else:
            # Regular update
            result = pipeline.update_vector_database(
                reset_db=args.reset_vector_db,
                specific_laws=args.specific_laws
            )
        
        if "error" in result:
            print(f"❌ Vector database update failed: {result['error']}")
        else:
            print("✅ Vector database update completed successfully!")
        return
    
    # Get law files
    if args.laws:
        law_files = args.laws
    else:
        law_files = get_law_files(args.data_dir)
    
    if not law_files:
        print("No law files specified or found. Use --laws to specify files or --list-laws to see available files.")
        return
    
    print(f"Processing {len(law_files)} law files:")
    for law_file in law_files:
        law_name = get_law_name_from_path(law_file)
        print(f"  - {law_name}: {law_file}")
    
    # Initialize and run pipeline
    try:
        pipeline = DatasetPipeline(vector_db_path=args.vector_db_path)
        
        print(f"Starting pipeline from: {args.start_from}")
        if args.reset_db:
            print("Resetting vector database")
        
        result = pipeline.run(
            laws=law_files,
            reset_db=args.reset_db,
            start_from=args.start_from
        )
        
        if result:
            print("✅ Pipeline completed successfully!")
            print(f"Processed {result['pipeline_info']['total_laws_processed']} laws")
            print(f"Extracted {result['pipeline_info']['total_sections']} sections")
        else:
            print("❌ Pipeline failed or no results generated")
            
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        raise

if __name__ == "__main__":
    main() 