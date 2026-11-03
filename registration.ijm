// @@REGISTRATION_RUST_START@@
macro "Registration (drift correction)" {

// Translation drift correction via 2-D Fourier cross-correlation.
// Rust port of GPU_trans_f_hs2.m  Copyright 2026 Emmanuel Derivery @DeriveryLab

// ---- Detect mode: image open vs folder ----
path     = getDirectory("plugins");
hasImage = (nImages > 0);

if (hasImage) {
    if (getDirectory("image") == "")
        exit("Please save the image to disk before running this macro.");
    inputDir  = getDirectory("image");
    imageName = getInfo("image.filename");
    if (imageName == "") imageName = getTitle();
} else {
    inputDir = getDirectory("Select folder containing TIFF hyperstacks to register");
    if (inputDir == "") exit("No folder selected.");
    fileList = getFileList(inputDir);
    nTiff = 0;
    for (i = 0; i < fileList.length; i++) {
        flower = toLowerCase(fileList[i]);
        if (endsWith(flower, ".tif") || endsWith(flower, ".tiff")) nTiff++;
    }
}

// ---- Locate binary ----
os        = getInfo("os.name");
isWindows = startsWith(os, "Windows");

if (isWindows) {
    binaryName = "registration.exe";
    serverBin  = "Z:\\Image_processing_repo\\standalone\\RUST_registration\\registration.exe";
} else {
    binaryName = "registration";
    serverBin  = "/mnt/deriverylab_NAS/Image_processing_repo/standalone/RUST_registration/registration";
}

binary = path + binaryName;
if (File.exists(binary)) {
    binarySource = "Plugins folder:  " + binary;
} else if (File.exists(serverBin)) {
    binary = serverBin;
    binarySource = "Server (NAS):    " + serverBin;
} else {
    exit("registration binary not found in:\n  " + path +
         "\nor on server:\n  " + serverBin +
         "\nPlease install " + binaryName + " in your Fiji plugins folder.");
}

// ---- Dialog ----
modeArray   = newArray("All frames vs frame 1", "Incremental (each frame vs previous)");
subpixArray = newArray("Parabolic (fast)", "DFT (accurate)");
compArray   = newArray("multiCPU", "monoCPU", "GPU");

Dialog.create("Registration - drift correction");
Dialog.addMessage("Translation drift correction via 2-D Fourier cross-correlation.");
Dialog.addMessage("Port of GPU_trans_f_hs2.m");
Dialog.addMessage(" ");
Dialog.addMessage("RUST Binary: " + binarySource);
if (!hasImage) {
    Dialog.addMessage("Files detected: " + nTiff + " TIFF file(s) in folder");
}
Dialog.addMessage(" ");
Dialog.addNumber("Reference channel (1-based)", 1);
Dialog.addChoice("Registration mode", modeArray);
Dialog.addMessage(" ");
Dialog.addCheckbox("Restrict correlation to centred ROI?", false);
Dialog.addNumber("ROI size (pixels, used if above checked)", 512);
Dialog.addMessage(" ");
Dialog.addChoice("Sub-pixel method", subpixArray);
Dialog.addNumber("DFT upsample factor (accuracy = 1/N px, only for DFT)", 20);
Dialog.addMessage(" ");
Dialog.addCheckbox("Integer shifts only (no sub-pixel interpolation)?", false);
Dialog.addCheckbox("Save output as 16-bit unsigned (default: 32-bit float)?", false);
Dialog.addCheckbox("Process split stacks ({base}_C{c}_T{t}.tif)?", false);
Dialog.addMessage("Processing:");
Dialog.addChoice("Computation", compArray);
Dialog.show();

refChannel  = Dialog.getNumber();
regMode     = Dialog.getChoice();
doCrop      = Dialog.getCheckbox();
boxsize     = Dialog.getNumber();
subpix      = Dialog.getChoice();
upsample    = Dialog.getNumber();
intShifts   = Dialog.getCheckbox();
save16      = Dialog.getCheckbox();
splitStacks = Dialog.getCheckbox();
compiler    = Dialog.getChoice();

// ---- Build command ----
// With an image open, register only that file (--dir also accepts a file).
// Split stacks are grouped by base name across files, so they need the folder.
singleFile = hasImage && !splitStacks;
if (singleFile) {
    target = inputDir + imageName;
} else {
    target = inputDir;
    if (endsWith(target, "/") || endsWith(target, "\\"))
        target = substring(target, 0, lengthOf(target) - 1);
}

args = newArray(binary, "--dir=" + target, "--channel=" + refChannel);

if (regMode == "Incremental (each frame vs previous)") {
    args = Array.concat(args, "--iter=1");
}

if (doCrop) {
    args = Array.concat(args, "--crop");
    args = Array.concat(args, "--boxsize=" + d2s(boxsize, 0));
}

if (subpix == "DFT (accurate)") {
    args = Array.concat(args, "--subpixel=dft");
    args = Array.concat(args, "--upsample=" + d2s(upsample, 0));
} else {
    args = Array.concat(args, "--subpixel=parabolic");
}

if (intShifts) {
    args = Array.concat(args, "--integer-shifts");
}

if (save16) {
    args = Array.concat(args, "--u16");
}

if (splitStacks) {
    args = Array.concat(args, "--process-split-stacks");
}

if (compiler == "monoCPU") {
    args = Array.concat(args, "--threads=1");
} else if (compiler == "multiCPU") {
    args = Array.concat(args, "--threads=999");
} else {
    args = Array.concat(args, "--gpu");
}

// ---- Execute ----
outputPath = "";
if (singleFile) {
    dot = lastIndexOf(imageName, ".");
    if (dot >= 0) { stem = substring(imageName, 0, dot); }
    else          { stem = imageName; }
    outputPath = inputDir + stem + "_registered.tif";
}
ok = reg_run(args, outputPath);

// ---- Post-processing ----
if (singleFile) {
    if (ok) open(outputPath);
    else showMessage("Registration failed",
        "No " + stem + "_registered.tif was written.\n" +
        "The command and the tool's output are in the Log window.");
} else {
    showMessage("Registration complete",
        "All TIFF files in:\n" + inputDir +
        "\nhave been processed.\n" +
        "Registered files saved as *_registered.tif in the same folder.\n" +
        "Per-file offsets saved as *_offsets.csv.\n" +
        "The command and the tool's output are in the Log window.");
}

// Runs a[0] with arguments a[1..] directly, without cmd.exe or bash, so paths
// need no quoting. Logs the command and the tool's output, and returns true if
// `expected` was (re)written. ImageJ discards the tool's error stream: when a
// run fails, re-run the logged command in a terminal to see the error.
function reg_run(a, expected) {
    before = File.dateLastModified(expected);
    // exec() only takes a fixed list of strings, so the call is built as code
    code = "return exec(";
    for (i = 0; i < a.length; i++) {
        s = replace("" + a[i], "\\", "\\\\");
        s = replace(s, "\"", "\\\"");
        if (i > 0) code = code + ",";
        code = code + "\"" + s + "\"";
    }
    print(reg_cmd_line(a));
    print(eval(code + ");"));
    // Not `return a && b`: ImageJ's return only evaluates the first operand.
    written = false;
    if (File.exists(expected)) {
        if (File.dateLastModified(expected) != before) written = true;
    }
    return written;
}

// Command line for display, quoted so it can be pasted into a terminal.
function reg_cmd_line(a) {
    line = "";
    for (i = 0; i < a.length; i++) {
        s = "" + a[i];
        if (indexOf(s, " ") >= 0) s = "\"" + s + "\"";
        if (i > 0) line = line + " ";
        line = line + s;
    }
    return line;
}

}
// @@REGISTRATION_RUST_END@@
