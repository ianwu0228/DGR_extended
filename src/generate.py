#!/usr/bin/env python3
"""
Generate random .pt files compatible with DGR (Differentiable Global Router)
Based on the structure from data_process_CUGR2.py

This script creates random datasets that can be fed directly into DGR for testing.

Key fixes applied:
1. Layer indexing: Physical pin layers are 1-indexed (not 0-indexed) because metal layer 0 is not used
2. Layer count: Total layers = 2 * num_layers (horizontal + vertical layers)
3. Edge length dimensions: Horizontal edges have shape (ymax-1,), vertical edges have shape (xmax-1,)
4. Edge length format: Generated in CUGR2 format, DGR swaps them internally
"""

import torch
import random
import numpy as np
import sys
import os

# Add the current directory to Python path to import data module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import data


def generate_random_pt(
    xmax=16,
    ymax=16,
    num_nets=5,
    min_pins=2,
    max_pins=8,
    num_layers=3,
    out_path="random_dataset.pt",
    seed=None
):
    """
    Generate a random .pt file compatible with DGR.
    
    Args:
        xmax (int): Maximum x coordinate (grid width)
        ymax (int): Maximum y coordinate (grid height)  
        num_nets (int): Number of nets to generate
        min_pins (int): Minimum pins per net
        max_pins (int): Maximum pins per net
        num_layers (int): Number of routing layers
        out_path (str): Output file path
        seed (int): Random seed for reproducibility
    """
    
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    print(f"Generating random dataset: {xmax}x{ymax} grid, {num_nets} nets, {num_layers} layers")
    
    # === 1️⃣ Basic grid parameters ===
    m2_pitch = 0.1  # Arbitrary pitch value
    
    # === 2️⃣ Layer information ===
    # DGR expects layers to be indexed from 0 to num_layer-1
    # The total number of layers is calculated as: num_hor_layers + num_ver_layers
    # We need to create layers for both horizontal and vertical directions
    layers = []
    
    # Create layers for all routing layers (both horizontal and vertical)
    # The total number of layers will be: num_layers (hor) + num_layers (ver) = 2 * num_layers
    total_layers = 2 * num_layers
    for layer_idx in range(total_layers):
        layer_info = {
            'layer_index': layer_idx,
            'pitch': m2_pitch * (1.0 + layer_idx * 0.1),  # Slightly increasing pitch
            'unit_length_short_cost': 1.0 + layer_idx * 0.2,  # Increasing cost with layer
            'layerMinLength': 1.0 + layer_idx * 0.5  # Increasing min length
        }
        layers.append(layer_info)
    
    # === 3️⃣ Generate 3D capacity matrices ===
    # Create capacity matrices for each layer
    hor_cap_list = []
    ver_cap_list = []
    
    for layer_idx in range(num_layers):
        # Random capacity values between 5-15
        hor_cap = torch.randint(5, 16, (xmax, ymax - 1)).float()
        ver_cap = torch.randint(5, 16, (xmax - 1, ymax)).float()
        
        hor_cap_list.append(hor_cap)
        ver_cap_list.append(ver_cap)
    
    # Determine if horizontal layer is first (random)
    is_hor_first = random.choice([True, False])
    
    # Create 3D routing region
    region3D = data.routing_region_3D(xmax, ymax, (hor_cap_list, ver_cap_list), is_hor_first)
    
    # === 4️⃣ Generate 2D capacity matrices (sum across layers) ===
    hor_cap_2d = torch.stack(hor_cap_list).sum(dim=0)
    ver_cap_2d = torch.stack(ver_cap_list).sum(dim=0)
    
    # Create 2D routing region
    region = data.routing_region(xmax, ymax, cap_mat=(hor_cap_2d, ver_cap_2d))
    
    # === 5️⃣ Generate random nets with proper tree structure ===
    nets = []
    
    for net_idx in range(num_nets):
        num_pins = random.randint(min_pins, max_pins)
        net_name = f"net_{net_idx}"
        
        # Generate random pin coordinates (avoid duplicates)
        coords = set()
        while len(coords) < num_pins:
            x = random.randint(0, xmax - 1)
            y = random.randint(0, ymax - 1)
            coords.add((x, y))
        coords = list(coords)
        
        # Create pins with proper tree structure
        pin_list = []
        visited = [False] * (2 * num_pins)  # Allow for steiner points
        
        # Create physical pins
        for i, (x, y) in enumerate(coords):
            # Random layer assignment for physical pins (1-indexed, not 0-indexed!)
            # Metal layer 0 is not used in routing, so we start from 1
            low_layer = random.randint(1, num_layers)
            high_layer = random.randint(low_layer, num_layers)
            physical_pin_layers = [low_layer, high_layer]
            
            # Create pin with proper structure
            pin = data.Pin(
                x=x, 
                y=y, 
                is_steiner=False,
                parent_pin=None,
                child_pins=None,
                physical_pin_layers=physical_pin_layers
            )
            pin_list.append(pin)
            visited[i] = True
        
        # Create steiner points and establish tree structure
        # Simple star topology: all pins connect to first pin
        for i in range(1, num_pins):
            pin_list[i].set_parent(0)  # Connect to root pin
            pin_list[0].add_child(i)
        
        # Create Net object with proper structure
        net = data.Net(
            net_name=net_name,
            net_ID=net_idx,
            pins=[pin_list[:num_pins]],  # Wrap in list for tree structure
            num_pins=num_pins
        )
        nets.append(net)
    
    # === 6️⃣ Generate edge length information ===
    # Note: DGR swaps edge_length[0] and edge_length[1] from CUGR2 format
    # In CUGR2 format: edge_length[0] = horizontal, edge_length[1] = vertical
    # In DGR format: edge_length[0] = vertical, edge_length[1] = horizontal (after swap)
    
    # Generate in CUGR2 format (will be swapped by DGR)
    # After padding in util.py: hor_X3 should have shape (ymax,)
    # So edge_length[0] (horizontal) should have shape (ymax-1,) 
    hor_edge_lengths = torch.rand(ymax - 1) * 2.0 + 0.5  # Random lengths 0.5-2.5
    
    # After padding in util.py: ver_X3 should have shape (xmax,)
    # So edge_length[1] (vertical) should have shape (xmax-1,)
    ver_edge_lengths = torch.rand(xmax - 1) * 2.0 + 0.5  # Random lengths 0.5-2.5
    
    # Store in CUGR2 format: [horizontal, vertical]
    edge_length = [hor_edge_lengths, ver_edge_lengths]
    
    # === 7️⃣ Combine into results dictionary ===
    results = {
        'xmax': xmax,
        'ymax': ymax,
        'm2_pitch': m2_pitch,
        'layers': layers,
        'region3D': region3D,
        'region': region,
        'net': nets,
        'edge_length': edge_length
    }
    
    # === 8️⃣ Save to .pt file ===
    torch.save(results, out_path)
    
    print(f"✅ Random dataset saved to {out_path}")
    print(f"   Grid size: {xmax}×{ymax}")
    print(f"   Number of nets: {num_nets}")
    print(f"   Number of layers: {num_layers}")
    print(f"   Total pins: {sum(net.num_pins for net in nets)}")
    print(f"   Horizontal first: {is_hor_first}")
    
    return results


def generate_multiple_datasets(
    base_name="dataset",
    num_datasets=5,
    xmax_range=(8, 32),
    ymax_range=(8, 32),
    num_nets_range=(3, 10),
    output_dir="./generated_datasets"
):
    """
    Generate multiple random datasets with varying parameters.
    
    Args:
        base_name (str): Base name for generated files
        num_datasets (int): Number of datasets to generate
        xmax_range (tuple): Range for xmax (min, max)
        ymax_range (tuple): Range for ymax (min, max) 
        num_nets_range (tuple): Range for number of nets (min, max)
        output_dir (str): Directory to save datasets
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(num_datasets):
        xmax = random.randint(*xmax_range)
        ymax = random.randint(*ymax_range)
        num_nets = random.randint(*num_nets_range)
        
        out_path = os.path.join(output_dir, f"{base_name}_{i:03d}.pt")
        
        generate_random_pt(
            xmax=xmax,
            ymax=ymax,
            num_nets=num_nets,
            out_path=out_path,
            seed=i  # Use index as seed for reproducibility
        )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate random .pt files for DGR")
    parser.add_argument("--xmax", type=int, default=16, help="Grid width")
    parser.add_argument("--ymax", type=int, default=16, help="Grid height")
    parser.add_argument("--nets", type=int, default=5, help="Number of nets")
    parser.add_argument("--min-pins", type=int, default=2, help="Minimum pins per net")
    parser.add_argument("--max-pins", type=int, default=8, help="Maximum pins per net")
    parser.add_argument("--layers", type=int, default=3, help="Number of routing layers")
    parser.add_argument("--output", type=str, default="random_dataset.pt", help="Output file path")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--multiple", type=int, default=None, help="Generate multiple datasets")
    parser.add_argument("--output-dir", type=str, default="./generated_datasets", help="Output directory for multiple datasets")
    
    args = parser.parse_args()
    
    if args.multiple:
        print(f"Generating {args.multiple} datasets...")
        generate_multiple_datasets(
            num_datasets=args.multiple,
            output_dir=args.output_dir
        )
    else:
        generate_random_pt(
            xmax=args.xmax,
            ymax=args.ymax,
            num_nets=args.nets,
            min_pins=args.min_pins,
            max_pins=args.max_pins,
            num_layers=args.layers,
            out_path=args.output,
            seed=args.seed
        )
