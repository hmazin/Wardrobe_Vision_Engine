#!/usr/bin/env python3
"""
GUI Launcher for Image Detection V1 Project
Provides easy access to all scripts and applications in the project.
Includes model management for selecting and assigning models to detection scripts.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import subprocess
import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Project root directory
PROJECT_ROOT = Path(__file__).parent.absolute()
CONFIG_FILE = PROJECT_ROOT / "gui_config.json"


class ModelManager:
    """Manages model discovery and configuration."""
    
    def __init__(self, project_root):
        self.project_root = project_root
        self.models = {}
        self.scan_models()
    
    def scan_models(self):
        """Scan for all .pt model files in the project."""
        self.models = {}
        
        # Scan root directory
        for pt_file in self.project_root.glob("*.pt"):
            self._add_model(pt_file)
        
        # Scan runs directory
        runs_dir = self.project_root / "runs"
        if runs_dir.exists():
            for pt_file in runs_dir.rglob("*.pt"):
                self._add_model(pt_file)
        
        # Also check common external locations
        external_paths = [
            Path("/home/tensi/runs/detect"),
        ]
        
        for ext_path in external_paths:
            if ext_path.exists():
                for pt_file in ext_path.rglob("*.pt"):
                    self._add_model(pt_file)
    
    def _add_model(self, model_path):
        """Add a model to the collection."""
        try:
            rel_path = model_path.relative_to(self.project_root) if model_path.is_relative_to(self.project_root) else model_path
            model_name = model_path.stem
            
            # Determine model type
            model_type = "unknown"
            if "seg" in model_name.lower():
                model_type = "segmentation"
            elif any(x in model_name for x in ["best", "last"]):
                model_type = "trained"
            elif any(x in model_name for x in ["yolov8", "yolo11"]):
                model_type = "pretrained"
            
            # Get file size
            size_mb = model_path.stat().st_size / (1024 * 1024)
            
            # Get modification time
            mod_time = datetime.fromtimestamp(model_path.stat().st_mtime)
            
            self.models[str(model_path)] = {
                "name": model_name,
                "path": str(model_path),
                "relative_path": str(rel_path),
                "type": model_type,
                "size_mb": round(size_mb, 2),
                "modified": mod_time.strftime("%Y-%m-%d %H:%M"),
                "exists": model_path.exists()
            }
        except Exception as e:
            print(f"Error adding model {model_path}: {e}")
    
    def get_models_by_type(self, model_type=None):
        """Get models filtered by type."""
        if model_type is None:
            return self.models
        return {k: v for k, v in self.models.items() if v["type"] == model_type}
    
    def get_model_info(self, model_path):
        """Get information about a specific model."""
        return self.models.get(model_path, None)


class ScriptLauncher:
    """Main GUI application for launching project scripts."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Image Detection V1 - Script Launcher")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # Store running processes
        self.running_processes = {}
        
        # Initialize model manager
        self.model_manager = ModelManager(PROJECT_ROOT)
        
        # Load configuration
        self.config = self.load_config()
        
        # Define script categories with model requirements
        self.scripts = {
            "Real-time Detection": [
                {
                    "name": "Basic YOLO Detection",
                    "file": "TENSI_Yolo8.py",
                    "description": "Real-time object detection using YOLOv8x (all COCO classes)",
                    "icon": "🎯",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt"
                },
                {
                    "name": "Object Identification (Filtered)",
                    "file": "TENSI_Object_Identification",
                    "description": "Object detection with class filtering (e.g., person only)",
                    "icon": "👤",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8m.pt"
                },
                {
                    "name": "Garment Detection with Colors",
                    "file": "TENSI_Garment_Identification",
                    "description": "Custom garment detection (6 classes) with color identification",
                    "icon": "👕",
                    "requires_model": True,
                    "model_type": "trained",
                    "default_model": None
                },
                {
                    "name": "Object Detection with Colors",
                    "file": "TENSI_Yolo8_Colors",
                    "description": "General object detection with color analysis",
                    "icon": "🌈",
                    "requires_model": True,
                    "model_type": "pretrained",
                    "default_model": "yolov8x.pt"
                },
                {
                    "name": "Segmentation with Colors",
                    "file": "TENSI_Yolo8Seg_Colors",
                    "description": "Segmentation-based detection with accurate color extraction",
                    "icon": "🎨",
                    "requires_model": True,
                    "model_type": "segmentation",
                    "default_model": "yolov8x-seg.pt"
                },
                {
                    "name": "Trained YOLO Model",
                    "file": "TENSI_TrainedYOLO",
                    "description": "Run inference with custom trained model",
                    "icon": "🎓",
                    "requires_model": True,
                    "model_type": "trained",
                    "default_model": None
                },
                {
                    "name": "Fashion-MNIST Classifier",
                    "file": "fashion_mnist_camera.py",
                    "description": "Fashion-MNIST classification using custom CNN",
                    "icon": "👗",
                    "requires_model": False,
                    "model_type": None,
                    "default_model": "fashion_mnist_cnn.pth"
                }
            ],
            "Model Training": [
                {
                    "name": "Train DeepFashion2 Model",
                    "file": "train_deepfashion2.py",
                    "description": "Train YOLOv8 on DeepFashion2 dataset (6 garment classes)",
                    "icon": "🏋️",
                    "requires_model": False
                },
                {
                    "name": "Train DeepFashion2 V2",
                    "file": "train_deepfashion2_V2",
                    "description": "Alternative training script (V2)",
                    "icon": "🏋️",
                    "requires_model": False
                }
            ],
            "Data Conversion": [
                {
                    "name": "Convert DeepFashion2 to YOLO",
                    "file": "convert_deepfashion2_to_yolo.py",
                    "description": "Convert DeepFashion2 dataset from Kaggle format to YOLO",
                    "icon": "🔄",
                    "requires_model": False
                },
                {
                    "name": "Convert ModaNet to YOLO",
                    "file": "convert_modanet.py",
                    "description": "Convert ModaNet COCO annotations to YOLO format",
                    "icon": "🔄",
                    "requires_model": False
                },
                {
                    "name": "Clean ModaNet Annotations",
                    "file": "clean_modanet_coco.py",
                    "description": "Remove invalid bounding boxes from ModaNet annotations",
                    "icon": "🧹",
                    "requires_model": False
                },
                {
                    "name": "Link ModaNet Images",
                    "file": "link_modanet_images.py",
                    "description": "Create symbolic links for ModaNet images",
                    "icon": "🔗",
                    "requires_model": False
                }
            ],
            "Utilities": [
                {
                    "name": "Show Model Classes",
                    "file": "Show_list",
                    "description": "Display available classes in YOLOv8x model",
                    "icon": "📋",
                    "requires_model": False
                },
                {
                    "name": "Convert Videos to Teams Format",
                    "file": "convert_videos_to_teams.py",
                    "description": "Convert video files to Teams-compatible MP4 (H.264)",
                    "icon": "🎬",
                    "requires_model": False
                }
            ]
        }
        
        self.setup_ui()
        
    def load_config(self):
        """Load configuration from file."""
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, 'r') as f:
                    return json.load(f)
            except:
                return {"model_assignments": {}}
        return {"model_assignments": {}}
    
    def save_config(self):
        """Save configuration to file."""
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(self.config, f, indent=2)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save configuration: {e}")
    
    def setup_ui(self):
        """Create the user interface."""
        # Header
        header_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        header_frame.pack(fill=tk.X, padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="🚀 Image Detection V1 - Script Launcher",
            font=('Arial', 20, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        # Main container with notebook (tabs)
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 1: Script Launcher
        script_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(script_frame, text="📜 Scripts")
        self.setup_script_tab(script_frame)
        
        # Tab 2: Model Manager
        model_frame = tk.Frame(notebook, bg='#f0f0f0')
        notebook.add(model_frame, text="🤖 Models")
        self.setup_model_tab(model_frame)
        
        # Status bar
        status_frame = tk.Frame(self.root, bg='#34495e', height=30)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready",
            font=('Arial', 10),
            bg='#34495e',
            fg='white',
            anchor=tk.W
        )
        self.status_label.pack(fill=tk.X, padx=10, pady=5)
        
        # Initialize with first category
        self.current_category = "Real-time Detection"
        self.update_script_list()
    
    def setup_script_tab(self, parent):
        """Setup the script launcher tab."""
        # Main container
        main_container = tk.Frame(parent, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Script list
        left_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Category selector
        category_label = tk.Label(
            left_panel,
            text="Select Category:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        category_label.pack(pady=(10, 5))
        
        self.category_var = tk.StringVar(value="Real-time Detection")
        category_combo = ttk.Combobox(
            left_panel,
            textvariable=self.category_var,
            values=list(self.scripts.keys()),
            state='readonly',
            font=('Arial', 11),
            width=25
        )
        category_combo.pack(pady=5, padx=10)
        category_combo.bind('<<ComboboxSelected>>', self.on_category_change)
        
        # Script list with scrollbar
        list_frame = tk.Frame(left_panel, bg='white')
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.script_listbox = tk.Listbox(
            list_frame,
            font=('Arial', 11),
            selectmode=tk.SINGLE,
            yscrollcommand=scrollbar.set,
            bg='#fafafa',
            relief=tk.FLAT,
            borderwidth=1
        )
        self.script_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.script_listbox.bind('<<ListboxSelect>>', self.on_script_select)
        self.script_listbox.bind('<Double-Button-1>', self.run_selected_script)
        
        scrollbar.config(command=self.script_listbox.yview)
        
        # Model selection for current script
        self.model_selection_frame = tk.Frame(left_panel, bg='white')
        self.model_selection_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.model_label = tk.Label(
            self.model_selection_frame,
            text="Model:",
            font=('Arial', 10, 'bold'),
            bg='white'
        )
        self.model_label.pack(side=tk.LEFT, padx=5)
        
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(
            self.model_selection_frame,
            textvariable=self.model_var,
            state='readonly',
            font=('Arial', 10),
            width=30
        )
        self.model_combo.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        self.model_combo.bind('<<ComboboxSelected>>', self.on_model_change)
        
        # Buttons frame
        button_frame = tk.Frame(left_panel, bg='white')
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        run_button = tk.Button(
            button_frame,
            text="▶ Run Script",
            command=self.run_selected_script,
            font=('Arial', 11, 'bold'),
            bg='#27ae60',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        run_button.pack(side=tk.LEFT, padx=5)
        
        stop_button = tk.Button(
            button_frame,
            text="⏹ Stop",
            command=self.stop_running_script,
            font=('Arial', 11, 'bold'),
            bg='#e74c3c',
            fg='white',
            relief=tk.FLAT,
            padx=20,
            pady=8,
            cursor='hand2'
        )
        stop_button.pack(side=tk.LEFT, padx=5)
        
        # Recording controls
        recording_frame = tk.Frame(left_panel, bg='white')
        recording_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.record_var = tk.BooleanVar(value=False)
        record_checkbox = tk.Checkbutton(
            recording_frame,
            text="🔴 Record Video",
            variable=self.record_var,
            font=('Arial', 10, 'bold'),
            bg='white',
            fg='#e74c3c',
            activebackground='white',
            activeforeground='#e74c3c'
        )
        record_checkbox.pack(side=tk.LEFT)
        
        self.record_status_label = tk.Label(
            recording_frame,
            text="",
            font=('Arial', 9),
            bg='white',
            fg='#7f8c8d'
        )
        self.record_status_label.pack(side=tk.LEFT, padx=10)
        
        # Right panel - Description and output
        right_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        # Description frame
        desc_label = tk.Label(
            right_panel,
            text="Script Description:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        desc_label.pack(pady=(10, 5))
        
        self.desc_text = scrolledtext.ScrolledText(
            right_panel,
            height=8,
            font=('Arial', 10),
            bg='#fafafa',
            wrap=tk.WORD,
            relief=tk.FLAT,
            borderwidth=1
        )
        self.desc_text.pack(fill=tk.X, padx=10, pady=5)
        self.desc_text.config(state=tk.DISABLED)
        
        # Output frame
        output_label = tk.Label(
            right_panel,
            text="Output:",
            font=('Arial', 12, 'bold'),
            bg='white'
        )
        output_label.pack(pady=(10, 5))
        
        self.output_text = scrolledtext.ScrolledText(
            right_panel,
            height=15,
            font=('Courier', 9),
            bg='#1e1e1e',
            fg='#d4d4d4',
            wrap=tk.WORD,
            relief=tk.FLAT,
            borderwidth=1
        )
        self.output_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
    
    def setup_model_tab(self, parent):
        """Setup the model manager tab."""
        # Top frame - Model list
        top_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, borderwidth=2)
        top_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header with refresh button
        header_frame = tk.Frame(top_frame, bg='white')
        header_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(
            header_frame,
            text="Available Models:",
            font=('Arial', 14, 'bold'),
            bg='white'
        ).pack(side=tk.LEFT)
        
        refresh_btn = tk.Button(
            header_frame,
            text="🔄 Refresh",
            command=self.refresh_models,
            font=('Arial', 10),
            bg='#3498db',
            fg='white',
            relief=tk.FLAT,
            padx=10,
            pady=5
        )
        refresh_btn.pack(side=tk.RIGHT)
        
        # Model tree view
        tree_frame = tk.Frame(top_frame, bg='white')
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        h_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Treeview
        self.model_tree = ttk.Treeview(
            tree_frame,
            columns=("Type", "Size", "Modified", "Path"),
            show="tree headings",
            yscrollcommand=v_scrollbar.set,
            xscrollcommand=h_scrollbar.set
        )
        
        self.model_tree.heading("#0", text="Model Name")
        self.model_tree.heading("Type", text="Type")
        self.model_tree.heading("Size", text="Size (MB)")
        self.model_tree.heading("Modified", text="Modified")
        self.model_tree.heading("Path", text="Path")
        
        self.model_tree.column("#0", width=200)
        self.model_tree.column("Type", width=100)
        self.model_tree.column("Size", width=80)
        self.model_tree.column("Modified", width=150)
        self.model_tree.column("Path", width=400)
        
        self.model_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scrollbar.config(command=self.model_tree.yview)
        h_scrollbar.config(command=self.model_tree.xview)
        
        # Bottom frame - Model assignments
        bottom_frame = tk.Frame(parent, bg='white', relief=tk.RAISED, borderwidth=2)
        bottom_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        tk.Label(
            bottom_frame,
            text="Model Assignments:",
            font=('Arial', 14, 'bold'),
            bg='white'
        ).pack(pady=10)
        
        # Assignment tree
        assign_frame = tk.Frame(bottom_frame, bg='white')
        assign_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        assign_v_scrollbar = ttk.Scrollbar(assign_frame, orient=tk.VERTICAL)
        assign_v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.assign_tree = ttk.Treeview(
            assign_frame,
            columns=("Current Model", "Model Path"),
            show="tree headings",
            yscrollcommand=assign_v_scrollbar.set
        )
        
        self.assign_tree.heading("#0", text="Script")
        self.assign_tree.heading("Current Model", text="Current Model")
        self.assign_tree.heading("Model Path", text="Model Path")
        
        self.assign_tree.column("#0", width=250)
        self.assign_tree.column("Current Model", width=200)
        self.assign_tree.column("Model Path", width=500)
        
        self.assign_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        assign_v_scrollbar.config(command=self.assign_tree.yview)
        
        self.assign_tree.bind('<Double-Button-1>', self.edit_model_assignment)
        
        # Buttons for assignments
        assign_btn_frame = tk.Frame(bottom_frame, bg='white')
        assign_btn_frame.pack(pady=10)
        
        tk.Button(
            assign_btn_frame,
            text="Edit Assignment",
            command=self.edit_model_assignment,
            font=('Arial', 10),
            bg='#3498db',
            fg='white',
            relief=tk.FLAT,
            padx=15,
            pady=5
        ).pack(side=tk.LEFT, padx=5)
        
        tk.Button(
            assign_btn_frame,
            text="Save All",
            command=self.save_config,
            font=('Arial', 10),
            bg='#27ae60',
            fg='white',
            relief=tk.FLAT,
            padx=15,
            pady=5
        ).pack(side=tk.LEFT, padx=5)
        
        # Populate model tree and assignments
        self.refresh_models()
        self.update_assignments()
    
    def refresh_models(self):
        """Refresh the model list."""
        self.model_manager.scan_models()
        
        # Clear tree
        for item in self.model_tree.get_children():
            self.model_tree.delete(item)
        
        # Group by type
        by_type = {}
        for path, info in self.model_manager.models.items():
            model_type = info["type"]
            if model_type not in by_type:
                by_type[model_type] = []
            by_type[model_type].append((path, info))
        
        # Add to tree
        for model_type in sorted(by_type.keys()):
            type_node = self.model_tree.insert("", tk.END, text=f"{model_type.upper()}", open=True)
            for path, info in sorted(by_type[model_type], key=lambda x: x[1]["name"]):
                self.model_tree.insert(
                    type_node,
                    tk.END,
                    text=info["name"],
                    values=(
                        info["type"],
                        info["size_mb"],
                        info["modified"],
                        info["path"]
                    ),
                    tags=(path,)
                )
        
        if hasattr(self, 'status_label'):
            self.status_label.config(text=f"Found {len(self.model_manager.models)} models")
    
    def update_assignments(self):
        """Update the model assignment tree."""
        # Clear tree
        for item in self.assign_tree.get_children():
            self.assign_tree.delete(item)
        
        # Add assignments for all detection scripts
        assignments = self.config.get("model_assignments", {})
        
        for category, script_list in self.scripts.items():
            for script in script_list:
                if script.get("requires_model", False):
                    script_key = f"{category}::{script['file']}"
                    assigned_model = assignments.get(script_key, script.get("default_model"))
                    
                    # Handle None or empty values
                    if not assigned_model:
                        assigned_model = "Not set"
                    
                    # Get full path if it's a relative path
                    if assigned_model and assigned_model != "Not set":
                        model_path = Path(assigned_model)
                        if not model_path.is_absolute():
                            model_path = PROJECT_ROOT / model_path
                        if model_path.exists():
                            assigned_model = str(model_path)
                        else:
                            assigned_model = f"{assigned_model} (not found)"
                    
                    # Extract model name for display
                    if assigned_model != "Not set" and "/" in assigned_model:
                        model_display_name = assigned_model.split("/")[-1]
                    else:
                        model_display_name = assigned_model
                    
                    self.assign_tree.insert(
                        "",
                        tk.END,
                        text=script["name"],
                        values=(model_display_name, assigned_model),
                        tags=(script_key,)
                    )
    
    def edit_model_assignment(self, event=None):
        """Edit model assignment for selected script."""
        selection = self.assign_tree.selection()
        if not selection:
            messagebox.showinfo("No Selection", "Please select a script to assign a model.")
            return
        
        item = self.assign_tree.item(selection[0])
        script_key = item["tags"][0] if item["tags"] else None
        
        if not script_key:
            return
        
        # Get available models
        models = list(self.model_manager.models.keys())
        if not models:
            messagebox.showwarning("No Models", "No models found. Please refresh the model list.")
            return
        
        # Create selection dialog
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Model")
        dialog.geometry("600x400")
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(
            dialog,
            text=f"Select model for: {item['text']}",
            font=('Arial', 12, 'bold')
        ).pack(pady=10)
        
        # Model list
        list_frame = tk.Frame(dialog)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        model_listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set, font=('Arial', 10))
        model_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=model_listbox.yview)
        
        for model_path in sorted(models):
            model_info = self.model_manager.models[model_path]
            display = f"{model_info['name']} ({model_info['type']}) - {model_info['size_mb']} MB"
            model_listbox.insert(tk.END, display)
        
        selected_model = [None]
        
        def on_select():
            selection = model_listbox.curselection()
            if selection:
                idx = selection[0]
                selected_model[0] = sorted(models)[idx]
                dialog.destroy()
        
        def on_cancel():
            dialog.destroy()
        
        model_listbox.bind('<Double-Button-1>', lambda e: on_select())
        
        # Buttons
        btn_frame = tk.Frame(dialog)
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="Select", command=on_select, bg='#27ae60', fg='white', padx=20).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Cancel", command=on_cancel, bg='#95a5a6', fg='white', padx=20).pack(side=tk.LEFT, padx=5)
        
        dialog.wait_window()
        
        if selected_model[0]:
            if "model_assignments" not in self.config:
                self.config["model_assignments"] = {}
            self.config["model_assignments"][script_key] = selected_model[0]
            self.save_config()
            self.update_assignments()
            self.update_model_combo()
    
    def update_script_list(self):
        """Update the script listbox with scripts from current category."""
        self.script_listbox.delete(0, tk.END)
        category = self.category_var.get()
        self.current_category = category
        
        for script in self.scripts[category]:
            display_name = f"{script['icon']} {script['name']}"
            self.script_listbox.insert(tk.END, display_name)
        
        self.update_model_combo()
    
    def update_model_combo(self):
        """Update model combo box for selected script."""
        selection = self.script_listbox.curselection()
        if not selection:
            self.model_combo['values'] = []
            self.model_combo.set("")
            return
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        
        if not script.get("requires_model", False):
            self.model_combo['values'] = []
            self.model_combo.set("N/A")
            return
        
        # Get available models
        model_type = script.get("model_type")
        if model_type:
            available_models = self.model_manager.get_models_by_type(model_type)
        else:
            available_models = self.model_manager.models
        
        # Get assigned model
        script_key = f"{category}::{script['file']}"
        assignments = self.config.get("model_assignments", {})
        assigned_model = assignments.get(script_key, script.get("default_model"))
        
        # Build combo values
        model_list = []
        selected_idx = 0
        for i, (path, info) in enumerate(sorted(available_models.items(), key=lambda x: x[1]["name"])):
            display = f"{info['name']} ({info['type']})"
            model_list.append(display)
            if assigned_model and (path == assigned_model or info['name'] in assigned_model):
                selected_idx = i
        
        self.model_combo['values'] = model_list
        
        if model_list:
            if assigned_model:
                # Try to find the assigned model
                for path, info in sorted(available_models.items(), key=lambda x: x[1]["name"]):
                    if path == assigned_model or info['name'] in assigned_model:
                        self.model_combo.set(f"{info['name']} ({info['type']})")
                        break
                else:
                    self.model_combo.current(0)
            else:
                self.model_combo.current(0)
        else:
            self.model_combo.set("No models available")
    
    def on_category_change(self, event=None):
        """Handle category selection change."""
        self.update_script_list()
        self.desc_text.config(state=tk.NORMAL)
        self.desc_text.delete(1.0, tk.END)
        self.desc_text.config(state=tk.DISABLED)
    
    def on_script_select(self, event=None):
        """Handle script selection in listbox."""
        selection = self.script_listbox.curselection()
        if not selection:
            return
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        
        # Update description
        self.desc_text.config(state=tk.NORMAL)
        self.desc_text.delete(1.0, tk.END)
        desc = f"{script['name']}\n\n"
        desc += f"File: {script['file']}\n\n"
        desc += f"Description: {script['description']}\n\n"
        desc += f"Category: {category}"
        if script.get("requires_model"):
            script_key = f"{category}::{script['file']}"
            assignments = self.config.get("model_assignments", {})
            assigned_model = assignments.get(script_key, script.get("default_model", "Not set"))
            desc += f"\n\nModel: {assigned_model}"
        self.desc_text.insert(1.0, desc)
        self.desc_text.config(state=tk.DISABLED)
        
        self.status_label.config(text=f"Selected: {script['name']}")
        self.update_model_combo()
    
    def on_model_change(self, event=None):
        """Handle model selection change."""
        selection = self.script_listbox.curselection()
        if not selection:
            return
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        
        selected_model_display = self.model_var.get()
        if not selected_model_display or selected_model_display == "N/A":
            return
        
        # Find the model path
        model_type = script.get("model_type")
        if model_type:
            available_models = self.model_manager.get_models_by_type(model_type)
        else:
            available_models = self.model_manager.models
        
        for path, info in available_models.items():
            display = f"{info['name']} ({info['type']})"
            if display == selected_model_display:
                # Save assignment
                script_key = f"{category}::{script['file']}"
                if "model_assignments" not in self.config:
                    self.config["model_assignments"] = {}
                self.config["model_assignments"][script_key] = path
                self.save_config()
                self.update_assignments()
                self.status_label.config(text=f"Model assigned: {info['name']}")
                break
    
    def get_selected_script(self):
        """Get the currently selected script info."""
        selection = self.script_listbox.curselection()
        if not selection:
            messagebox.showwarning("No Selection", "Please select a script to run.")
            return None
        
        idx = selection[0]
        category = self.category_var.get()
        script = self.scripts[category][idx]
        return script
    
    def run_selected_script(self, event=None):
        """Run the selected script."""
        script = self.get_selected_script()
        if not script:
            return
        
        script_path = PROJECT_ROOT / script['file']
        
        if not script_path.exists():
            messagebox.showerror(
                "File Not Found",
                f"Script file not found:\n{script_path}"
            )
            return
        
        # Get assigned model if required
        env_vars = {}
        if script.get("requires_model"):
            script_key = f"{self.category_var.get()}::{script['file']}"
            assignments = self.config.get("model_assignments", {})
            assigned_model = assignments.get(script_key, script.get("default_model"))
            
            if assigned_model:
                env_vars["YOLO_MODEL_PATH"] = assigned_model
                self.log_output(f"Using model: {assigned_model}\n")
        
        # Check if recording is enabled (only for detection scripts)
        if script.get("requires_model") and self.record_var.get():
            # Create recordings directory
            recordings_dir = PROJECT_ROOT / "recordings"
            recordings_dir.mkdir(exist_ok=True)
            
            # Generate filename with timestamp
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            script_name = script['file'].replace('.py', '').replace('/', '_')
            # Use .mp4 extension for Teams compatibility
            video_filename = f"{script_name}_{timestamp}.mp4"
            video_path = recordings_dir / video_filename
            
            env_vars["RECORD_VIDEO"] = "1"
            env_vars["RECORD_VIDEO_PATH"] = str(video_path)
            self.log_output(f"Recording enabled: {video_path}\n")
            self.record_status_label.config(text=f"Recording to: {video_filename}", fg='#e74c3c')
        else:
            self.record_status_label.config(text="", fg='#7f8c8d')
        
        # Check if already running
        if script['file'] in self.running_processes:
            response = messagebox.askyesno(
                "Script Already Running",
                f"{script['name']} is already running.\n\n"
                "Do you want to stop it and start a new instance?"
            )
            if response:
                self.stop_script(script['file'])
            else:
                return
        
        # Log to output
        self.log_output(f"Starting: {script['name']}\n")
        self.log_output(f"File: {script['file']}\n")
        if env_vars:
            self.log_output(f"Model: {env_vars.get('YOLO_MODEL_PATH', 'N/A')}\n")
        self.log_output("-" * 50 + "\n")
        
        try:
            # Determine if it's a Python file
            if script['file'].endswith('.py') or not script['file'].endswith('.sh'):
                # Run Python script
                process = subprocess.Popen(
                    [sys.executable, str(script_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env={**os.environ, **env_vars}
                )
            else:
                # Run as shell script
                process = subprocess.Popen(
                    ['bash', str(script_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    universal_newlines=True,
                    env={**os.environ, **env_vars}
                )
            
            self.running_processes[script['file']] = process
            self.status_label.config(text=f"Running: {script['name']}")
            
            # Start thread to read output
            import threading
            thread = threading.Thread(
                target=self.read_process_output,
                args=(process, script['file']),
                daemon=True
            )
            thread.start()
            
        except Exception as e:
            self.log_output(f"Error: {str(e)}\n")
            messagebox.showerror("Error", f"Failed to start script:\n{str(e)}")
    
    def read_process_output(self, process, script_file):
        """Read output from running process."""
        try:
            for line in iter(process.stdout.readline, ''):
                if line:
                    self.log_output(line)
            
            process.wait()
            
            if process.returncode == 0:
                self.log_output(f"\n✓ Process completed successfully.\n")
            else:
                self.log_output(f"\n✗ Process exited with code {process.returncode}.\n")
            
            # Remove from running processes
            if script_file in self.running_processes:
                del self.running_processes[script_file]
            
            self.status_label.config(text="Ready")
            self.root.after(0, lambda: self.record_status_label.config(text="", fg='#7f8c8d'))
            
        except Exception as e:
            self.log_output(f"Error reading output: {str(e)}\n")
    
    def log_output(self, text):
        """Add text to output window (thread-safe)."""
        self.root.after(0, self._append_output, text)
    
    def _append_output(self, text):
        """Append text to output (called from main thread)."""
        self.output_text.insert(tk.END, text)
        self.output_text.see(tk.END)
    
    def stop_running_script(self):
        """Stop the currently selected running script."""
        script = self.get_selected_script()
        if not script:
            return
        
        if script['file'] not in self.running_processes:
            messagebox.showinfo("Not Running", f"{script['name']} is not currently running.")
            return
        
        self.stop_script(script['file'])
    
    def stop_script(self, script_file):
        """Stop a running script."""
        if script_file not in self.running_processes:
            return
        
        process = self.running_processes[script_file]
        
        try:
            process.terminate()
            # Wait a bit, then kill if still running
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
            
            self.log_output(f"\n⚠ Process terminated.\n")
            del self.running_processes[script_file]
            self.status_label.config(text="Ready")
            self.record_status_label.config(text="", fg='#7f8c8d')
            
        except Exception as e:
            self.log_output(f"Error stopping process: {str(e)}\n")


def main():
    """Main entry point."""
    root = tk.Tk()
    app = ScriptLauncher(root)
    
    # Handle window close
    def on_closing():
        # Stop all running processes
        for script_file, process in list(app.running_processes.items()):
            try:
                process.terminate()
                process.wait(timeout=1)
            except:
                process.kill()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
