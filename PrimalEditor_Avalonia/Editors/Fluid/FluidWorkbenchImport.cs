using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Views;

namespace PrimalEditor_Avalonia.Editors.Fluid;

public sealed partial class FluidWorkbenchWindow
{
    /// <summary>Imports an Alembic point cache or VDB grid through the optional pfx_converter tool.</summary>
    private async Task ImportFileAsync()
    {
        if (_busy || _closing) return;
        var top = TopLevel.GetTopLevel(this);
        if (top?.StorageProvider == null) return;

        try
        {
            var sources = await top.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
            {
                Title = "Import Alembic or OpenVDB",
                AllowMultiple = false,
                FileTypeFilter = new[]
                {
                    new FilePickerFileType("Alembic or OpenVDB") { Patterns = new[] { "*.abc", "*.vdb" } },
                    new FilePickerFileType("All files") { Patterns = new[] { "*" } },
                },
            });
            if (sources.Count == 0) return;
            var source = sources[0].Path.LocalPath;
            var extension = Path.GetExtension(source);
            var isAlembic = extension.Equals(".abc", StringComparison.OrdinalIgnoreCase);
            var isVdb = extension.Equals(".vdb", StringComparison.OrdinalIgnoreCase);
            if (!isAlembic && !isVdb)
            {
                _status.Text = "Choose an .abc Alembic file or a .vdb OpenVDB file.";
                return;
            }

            string? objectPath = null;
            string? gridName = null, gridUnit = null;
            float importedFps = ParseFloat(_fps.Text, 30);
            if (isAlembic)
            {
                var fpsInput = await new TextInputDialog("Alembic frame rate", "Explicit cache FPS (positive number):", _fps.Text ?? "30").ShowDialogAsync(this);
                if (fpsInput == null) return;
                if (!TryParsePositive(fpsInput, out importedFps))
                {
                    _status.Text = "FPS must be a finite positive number, for example 24 or 30.";
                    return;
                }
                objectPath = await new TextInputDialog("Alembic object path", "Optional object path (blank selects the first supported object):", "").ShowDialogAsync(this);
                if (objectPath == null) return;
                objectPath = objectPath.Trim();
            }
            else
            {
                gridName = await new TextInputDialog("OpenVDB grid", "Grid name to import:", string.IsNullOrWhiteSpace(_fieldName.Text) ? "density" : _fieldName.Text!.Trim()).ShowDialogAsync(this);
                if (gridName == null) return;
                gridName = gridName.Trim();
                if (gridName.Length == 0)
                {
                    _status.Text = "Enter the exact OpenVDB grid name to import.";
                    return;
                }
                gridUnit = await new TextInputDialog("Field unit", "Physical unit in the source (for example kg/m³ or m/s):", _fieldUnit.Text ?? "").ShowDialogAsync(this);
                if (gridUnit == null) return;
                if (string.IsNullOrWhiteSpace(gridUnit)) { _status.Text = "Specify the field unit before importing."; return; }
            }

            var outputExtension = isAlembic ? ".pcache" : ".pgrid";
            var output = await top.StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
            {
                Title = "Choose imported fluid cache output",
                SuggestedFileName = Path.GetFileNameWithoutExtension(source) + outputExtension,
                FileTypeChoices = new[]
                {
                    new FilePickerFileType(isAlembic ? "Prism point cache" : "Prism grid cache")
                    { Patterns = new[] { "*" + outputExtension } },
                },
            });
            if (output == null) return;
            var destination = output.Path.LocalPath;
            if (!Path.GetExtension(destination).Equals(outputExtension, StringComparison.OrdinalIgnoreCase))
                destination += outputExtension;

            var root = RuntimeLauncher.ResolveRepoRoot();
            if (root == null || !TryFindTool(root, "pfx_converter", out var converter))
            {
                _status.Text = "pfx_converter is unavailable. Build the optional ContentTools/pfx_converter target (currently supported by the macOS build) and try again.";
                return;
            }

            var existing = File.Exists(destination);
            if (existing)
            {
                var confirm = await ConfirmDialog.CreateDestructive(
                    "Replace existing cache?",
                    $"{Path.GetFileName(destination)} already exists. The original will be retained until conversion succeeds.",
                    "Replace").ShowDialogAsync(this);
                if (confirm != ConfirmResult.Discard) return;
            }

            var outputDirectory = Path.GetDirectoryName(destination);
            if (string.IsNullOrWhiteSpace(outputDirectory) || !Directory.Exists(outputDirectory))
            {
                _status.Text = "Choose an output file in an existing directory.";
                return;
            }

            // Keep the staging file beside the destination so final replacement stays on one volume.
            var staging = Path.Combine(outputDirectory,
                $".{Path.GetFileNameWithoutExtension(destination)}.{Guid.NewGuid():N}.import{outputExtension}");
            _busy = true;
            _cancelRequested = false;
            _status.Text = "Importing cache…";
            try
            {
                using var process = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = converter,
                        WorkingDirectory = root,
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true,
                    },
                };
                if (isAlembic)
                {
                    process.StartInfo.ArgumentList.Add("alembic");
                    process.StartInfo.ArgumentList.Add("--in");
                    process.StartInfo.ArgumentList.Add(source);
                    if (!string.IsNullOrWhiteSpace(objectPath))
                    {
                        process.StartInfo.ArgumentList.Add("--object");
                        process.StartInfo.ArgumentList.Add(objectPath);
                    }
                    process.StartInfo.ArgumentList.Add("--fps");
                    process.StartInfo.ArgumentList.Add(importedFps.ToString("G9", CultureInfo.InvariantCulture));
                }
                else
                {
                    process.StartInfo.ArgumentList.Add("vdb");
                    process.StartInfo.ArgumentList.Add(source);
                    process.StartInfo.ArgumentList.Add("--grid");
                    process.StartInfo.ArgumentList.Add(gridName!);
                }
                process.StartInfo.ArgumentList.Add("--out");
                process.StartInfo.ArgumentList.Add(staging);

                if (!process.Start()) throw new InvalidOperationException("The converter process did not start.");
                _process = process;
                var stdoutTask = ReadTailAsync(process.StandardOutput);
                var stderrTask = ReadTailAsync(process.StandardError);
                await process.WaitForExitAsync();
                var stdout = await stdoutTask;
                var stderr = await stderrTask;
                if (_closing || _cancelRequested)
                {
                    _status.Text = _closing ? _status.Text : "Import cancelled. Existing cache was left untouched.";
                    return;
                }
                if (process.ExitCode != 0)
                {
                    _status.Text = string.IsNullOrWhiteSpace(stderr)
                        ? $"pfx_converter exited with code {process.ExitCode}. {stdout.Trim()}"
                        : $"Import failed (exit {process.ExitCode}): {stderr.Trim()}";
                    return;
                }
                if (!File.Exists(staging) || new FileInfo(staging).Length == 0)
                {
                    _status.Text = "pfx_converter reported success but produced no cache file. The selected cache was not changed.";
                    return;
                }

                File.Move(staging, destination, overwrite: true);
                staging = "";
                RecordUndo();
                _applyingCase = true;
                _preset.SelectedItem = isAlembic ? "points" : "grid";
                _cachePath.Text = destination;
                if (isAlembic) _fps.Text = importedFps.ToString("G9", CultureInfo.InvariantCulture);
                else { _fieldName.Text = gridName; _fieldUnit.Text = gridUnit!.Trim(); }
                _applyingCase = false;
                _lastCaseSnapshot = JsonSerializer.Serialize(CaptureCase(), JsonOptions);
                _status.Text = $"Imported {Path.GetFileName(source)}. Case settings updated; use Save case to persist them.";
            }
            finally
            {
                if (_process != null && !_process.HasExited)
                {
                    try { _process.Kill(entireProcessTree: true); } catch { }
                }
                _process = null;
                _busy = false;
                if (!string.IsNullOrEmpty(staging))
                {
                    try { File.Delete(staging); } catch { }
                }
            }
        }
        catch (Exception ex)
        {
            if (!_closing) _status.Text = $"Could not import fluid cache: {ex.Message}";
        }
    }

}
