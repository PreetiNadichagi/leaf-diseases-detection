#!/usr/bin/env python3
"""
Augment images from a source folder to create a dataset of N images.
Usage:
  python scripts/augment_to_500.py --source test_images --out data/500_images --target 500 --include-originals

The script applies random transformations (rotate, flip, color jitter, crop, blur, noise)
and writes images as JPEG into the output folder. It writes a manifest.csv listing
created files and their source.
"""
import argparse
import os
import random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import csv

RANDOM_SEED = 42


def random_augment(img: Image.Image) -> Image.Image:
    # img is a PIL Image in RGB
    ops = []

    # random flip
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        ops.append('flip_lr')
    if random.random() < 0.2:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        ops.append('flip_tb')

    # random rotation
    if random.random() < 0.7:
        angle = random.uniform(-25, 25)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
        ops.append(f'rot{int(angle)}')

    # random crop + resize
    if random.random() < 0.6:
        w, h = img.size
        crop_frac = random.uniform(0.75, 0.98)
        new_w = int(w * crop_frac)
        new_h = int(h * crop_frac)
        left = random.randint(0, max(0, w - new_w))
        top = random.randint(0, max(0, h - new_h))
        img = img.crop((left, top, left + new_w, top + new_h)).resize((w, h), Image.LANCZOS)
        ops.append('crop')

    # color jitter
    if random.random() < 0.7:
        if random.random() < 0.5:
            factor = random.uniform(0.7, 1.3)
            img = ImageEnhance.Brightness(img).enhance(factor)
            ops.append(f'bright{factor:.2f}')
        if random.random() < 0.5:
            factor = random.uniform(0.7, 1.3)
            img = ImageEnhance.Contrast(img).enhance(factor)
            ops.append(f'contrast{factor:.2f}')
        if random.random() < 0.5:
            factor = random.uniform(0.85, 1.15)
            img = ImageEnhance.Color(img).enhance(factor)
            ops.append(f'color{factor:.2f}')

    # blur
    if random.random() < 0.25:
        r = random.uniform(0.5, 1.5)
        img = img.filter(ImageFilter.GaussianBlur(radius=r))
        ops.append(f'blur{r:.2f}')

    # add noise
    if random.random() < 0.25:
        arr = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 8.0, arr.shape)
        arr = arr + noise
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        ops.append('noise')

    # final resize ensure
    img = img.convert('RGB')
    return img, ops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='test_images', help='Source folder with existing images')
    parser.add_argument('--out', default='data/500_images', help='Output folder for augmented images')
    parser.add_argument('--target', type=int, default=500, help='Target number of images in output folder')
    parser.add_argument('--include-originals', action='store_true', help='Copy original images into output before augmenting')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    random.seed(args.seed)

    src = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # collect source images
    img_paths = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    if not img_paths:
        print('No source images found in', src)
        return

    # manifest path
    manifest = out / 'manifest.csv'
    existing = [p for p in out.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    existing_names = {p.name for p in existing}
    count = len(existing)
    print(f'Existing images in out folder: {count}')

    rows = []
    # optionally copy originals
    if args.include_originals:
        for p in img_paths:
            name = p.name
            if name in existing_names:
                continue
            dest = out / name
            try:
                Image.open(p).convert('RGB').save(dest, format='JPEG', quality=90)
                rows.append({'source': str(p), 'created': dest.name})
                existing_names.add(dest.name)
                count += 1
                if count >= args.target:
                    break
            except Exception as e:
                print('skip original', p, 'error', e)

    # generate augmentations until reaching target
    i = 0
    while count < args.target:
        src_p = random.choice(img_paths)
        try:
            img = Image.open(src_p).convert('RGB')
        except Exception as e:
            print('failed to open', src_p, e)
            continue
        aug_img, ops = random_augment(img)
        base = src_p.stem
        out_name = f"{base}_aug_{i}_{random.randint(0,9999)}.jpg"
        out_path = out / out_name
        try:
            aug_img.save(out_path, format='JPEG', quality=90)
            rows.append({'source': str(src_p), 'created': out_name, 'ops': ';'.join(ops)})
            count += 1
            i += 1
            if i % 50 == 0:
                print('created', count, 'images so far')
        except Exception as e:
            print('failed to save', out_path, e)

    # write manifest
    with open(manifest, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['source', 'created', 'ops']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in fieldnames})

    print('Finished. Total images in', out, ':', len([p for p in out.iterdir() if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')]))


if __name__ == '__main__':
    main()
