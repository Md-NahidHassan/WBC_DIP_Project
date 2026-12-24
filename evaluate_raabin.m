%% Batch Evaluation on Raabin-WBC (Original vs Ground Truth)
% Note: Place this script in the same folder containing 'Original' and 'Ground Truth'
clc; clear; close all;

origDir = 'Original';
gtDir   = 'Ground Truth';

% Read all images in Original folder (supports jpg, png, bmp, tif)
origFiles = [dir(fullfile(origDir, '*.jpg')); ...
             dir(fullfile(origDir, '*.png')); ...
             dir(fullfile(origDir, '*.bmp')); ...
             dir(fullfile(origDir, '*.tif'))];

gtFiles   = [dir(fullfile(gtDir, '*.jpg')); ...
             dir(fullfile(gtDir, '*.png')); ...
             dir(fullfile(gtDir, '*.bmp')); ...
             dir(fullfile(gtDir, '*.tif'))];

numImgs = min(length(origFiles), length(gtFiles));
fprintf('Found %d image pairs for evaluation.\n\n', numImgs);

if numImgs == 0
    error('No images found! Check folder names and subfolders inside Original / Ground Truth.');
end

% Preallocate metric arrays
dice_nuc   = zeros(numImgs, 1);
iou_nuc    = zeros(numImgs, 1);
acc_nuc    = zeros(numImgs, 1);

dice_cyto  = zeros(numImgs, 1);
iou_cyto   = zeros(numImgs, 1);
acc_cyto   = zeros(numImgs, 1);

dice_base  = zeros(numImgs, 1);
iou_base   = zeros(numImgs, 1);

nc_mae     = zeros(numImgs, 1);
runtimes   = zeros(numImgs, 1);

for i = 1:numImgs
    % Load Original image
    img = imread(fullfile(origDir, origFiles(i).name));
    
    % Load corresponding Ground Truth mask
    [~, baseName, ~] = fileparts(origFiles(i).name);
    gtMatch = dir(fullfile(gtDir, [baseName '.*']));
    if isempty(gtMatch)
        gtPath = fullfile(gtDir, gtFiles(i).name); % fallback by index
    else
        gtPath = fullfile(gtDir, gtMatch(1).name);
    end
    gtImg = imread(gtPath);
    
    % Resize GT if mismatch
    if size(gtImg,1) ~= size(img,1) || size(gtImg,2) ~= size(img,2)
        gtImg = imresize(gtImg, [size(img,1), size(img,2)], 'nearest');
    end
    
    % Convert Ground Truth to logical Nucleus & Cytoplasm masks
    % (In Raabin-WBC GT: Background = 0/black, Cytoplasm = gray/mid, Nucleus = white/high)
    if size(gtImg, 3) == 3
        gtGray = rgb2gray(gtImg);
    else
        gtGray = gtImg;
    end
    gt_nuc  = gtGray > 200;                      % Nucleus (brightest)
    gt_cyto = (gtGray > 40) & (gtGray <= 200);   % Cytoplasm (mid intensity)
    gt_wbc  = gt_nuc | gt_cyto;
    
    % ---- 1. BASELINE: Simple Grayscale Otsu ----
    gray = rgb2gray(img);
    base_mask = ~imbinarize(gray, graythresh(gray));
    dice_base(i) = dice(base_mask, gt_wbc);
    iou_base(i)  = jaccard(base_mask, gt_wbc);
    
    % ---- 2. PROPOSED METHOD: L*a*b* + Otsu + Morphology + XOR ----
    tic;
    % Preprocessing: 2D Median Filter
    img_filt = img;
    for c = 1:3
        img_filt(:,:,c) = medfilt2(img(:,:,c), [3 3]);
    end
    
    % RGB to L*a*b* Conversion (a* channel for nucleus)
    lab = rgb2lab(img_filt);
    a_norm = mat2gray(lab(:,:,2));
    
    % Nucleus Segmentation
    pred_nuc = imbinarize(a_norm, graythresh(a_norm));
    pred_nuc = imfill(pred_nuc, 'holes');
    pred_nuc = imopen(pred_nuc, strel('disk', 3));
    pred_nuc = bwareaopen(pred_nuc, 150);
    
    % Full WBC Extraction (HSV Saturation channel)
    hsv = rgb2hsv(img_filt);
    s_ch = hsv(:,:,2);
    pred_wbc = imbinarize(s_ch, graythresh(s_ch));
    pred_wbc = imfill(pred_wbc, 'holes');
    pred_wbc = imopen(pred_wbc, strel('disk', 3));
    pred_wbc = bwareaopen(pred_wbc, 300);
    pred_wbc = pred_wbc | pred_nuc;
    
    % Cytoplasm via Logical XOR
    pred_cyto = xor(pred_wbc, pred_nuc);
    pred_cyto = bwareaopen(pred_cyto, 50);
    runtimes(i) = toc;
    
    % ---- 3. Calculate Metrics ----
    dice_nuc(i)  = dice(pred_nuc, gt_nuc);
    iou_nuc(i)   = jaccard(pred_nuc, gt_nuc);
    acc_nuc(i)   = mean(pred_nuc(:) == gt_nuc(:)) * 100;
    
    dice_cyto(i) = dice(pred_cyto, gt_cyto);
    iou_cyto(i)  = jaccard(pred_cyto, gt_cyto);
    acc_cyto(i)  = mean(pred_cyto(:) == gt_cyto(:)) * 100;
    
    % N:C Ratio MAE
    gt_nc   = sum(gt_nuc(:)) / (sum(gt_cyto(:)) + eps);
    pred_nc = sum(pred_nuc(:)) / (sum(pred_cyto(:)) + eps);
    nc_mae(i) = abs(pred_nc - gt_nc);
    
    % Visualize the very first image as a quick sanity check
    if i == 1
        figure('Name', 'Sample Raabin-WBC Evaluation', 'Position', [80 80 1250 380]);
        subplot(1,4,1); imshow(img); title('Original');
        subplot(1,4,2); imshow(gtGray); title('Ground Truth');
        subplot(1,4,3); imshow(pred_nuc); title(sprintf('Pred Nucleus (Dice: %.2f)', dice_nuc(i)));
        subplot(1,4,4); imshow(pred_cyto); title(sprintf('Pred Cytoplasm (Dice: %.2f)', dice_cyto(i)));
    end
end

% ---- 4. Print Summary Results ----
fprintf('================ EVALUATION SUMMARY (%d images) ================\n', numImgs);
fprintf('Baseline (Grayscale Otsu) -> WBC Dice: %.4f | IoU: %.4f\n', mean(dice_base), mean(iou_base));
fprintf('Proposed Nucleus          -> Dice: %.4f | IoU: %.4f | Acc: %.2f%%\n', mean(dice_nuc), mean(iou_nuc), mean(acc_nuc));
fprintf('Proposed Cytoplasm        -> Dice: %.4f | IoU: %.4f | Acc: %.2f%%\n', mean(dice_cyto), mean(iou_cyto), mean(acc_cyto));
fprintf('N:C Ratio MAE             -> %.4f\n', mean(nc_mae));
fprintf('Avg. Runtime per Image    -> %.4f sec\n', mean(runtimes));
fprintf('=================================================================\n');