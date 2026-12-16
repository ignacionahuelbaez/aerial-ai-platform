'use client';

import { useState, useRef, useEffect } from 'react';
import { X, Upload, FileText, Loader2 } from 'lucide-react';
import { JobConfig } from '@/types/api';
import { api } from '@/lib/api';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { cn } from '@/lib/utils';

interface JobCreateModalProps {
  onOpenChange: (open: boolean) => void;
}

const DEFAULT_CONFIG: JobConfig = {
  model: 'yolov11m',
  confidence_threshold: 0.25,
  iou_threshold: 0.45,
  max_det: 300,
  classes: null,
  tracking: {
    enabled: true,
    tracker: 'bytetrack',
    track_buffer: 30,
    match_thresh: 0.8,
  },
  geo: {
    enabled: true,
    camera_model: 'pinhole',
  },
  preprocess: {
    tile_large_images: true,
    tile_size: 640,
    tile_overlap: 0.2,
  },
  output: {
    save_frames: false,
    save_annotated: true,
    export_formats: ['geojson'],
  },
};

export function JobCreateModal({ onOpenChange }: JobCreateModalProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [config, setConfig] = useState<JobConfig>(DEFAULT_CONFIG);
  const [files, setFiles] = useState<File[]>([]);
  const [dragActive, setDragActive] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const queryClient = useQueryClient();

  const createMutation = useMutation({
    mutationFn: async (formData: FormData) => {
      const response = await api.jobs.create(
        { config, source_type: 'UPLOAD' },
        files
      );
      return response;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
      setIsOpen(false);
      setFiles([]);
      setConfig(DEFAULT_CONFIG);
    },
    onError: (error) => {
      console.error('Failed to create job:', error);
      alert(`Failed to create job: ${error.message}`);
    },
  });

  useEffect(() => {
    setIsOpen(onOpenChange);
  }, [onOpenChange]);

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files) {
      const newFiles = Array.from(e.dataTransfer.files).filter((f) =>
        ['image/jpeg', 'image/png', 'image/tiff', 'video/mp4', 'video/quicktime'].includes(f.type)
      );
      setFiles((prev) => [...prev, ...newFiles]);
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const newFiles = Array.from(e.target.files).filter((f) =>
        ['image/jpeg', 'image/png', 'image/tiff', 'video/mp4', 'video/quicktime'].includes(f.type)
      );
      setFiles((prev) => [...prev, ...newFiles]);
    }
  };

  const removeFile = (index: number) => {
    setFiles((prev) => prev.filter((_, i) => i !== index));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const formData = new FormData();
    formData.append('config', JSON.stringify(config));
    formData.append('source_type', 'UPLOAD');
    files.forEach((file) => formData.append('files', file));
    createMutation.mutate(formData);
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="fixed inset-0 bg-black/50" onClick={() => onOpenChange(false)} />
      <div className="relative bg-card rounded-xl shadow-xl max-w-2xl w-full max-h-[90vh] overflow-hidden flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b">
          <h2 className="text-xl font-semibold">Create New Job</h2>
          <button
            onClick={() => onOpenChange(false)}
            className="p-1 rounded-lg hover:bg-accent text-muted-foreground"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Form */}
        <form onSubmit={handleSubmit} className="flex-1 overflow-y-auto p-4 space-y-6">
          {/* File Upload */}
          <div className="space-y-3">
            <label className="block text-sm font-medium">Images / Video</label>
            <div
              className={cn(
                'border-2 border-dashed rounded-lg p-8 text-center transition-colors',
                dragActive ? 'border-primary bg-primary/5' : 'border-muted-foreground/25'
              )}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept="image/jpeg,image/png,image/tiff,video/mp4,video/quicktime"
                onChange={handleFileSelect}
                className="hidden"
                id="file-upload"
              />
              <label htmlFor="file-upload" className="cursor-pointer">
                <Upload className="h-10 w-10 mx-auto text-muted-foreground mb-3" />
                <p className="text-muted-foreground">
                  Drag & drop images or videos, or click to browse
                </p>
                <p className="text-xs text-muted-foreground/70 mt-1">
                  JPG, PNG, TIFF, MP4, MOV (max 500MB each)
                </p>
              </label>
            </div>

            {files.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {files.map((file, index) => (
                  <div key={index} className="flex items-center gap-2 bg-muted rounded-lg px-3 py-1">
                    <FileText className="h-4 w-4 text-muted-foreground" />
                    <span className="text-sm truncate max-w-[200px]">{file.name}</span>
                    <span className="text-xs text-muted-foreground">
                      {(file.size / 1024 / 1024).toFixed(1)} MB
                    </span>
                    <button
                      type="button"
                      onClick={() => removeFile(index)}
                      className="text-muted-foreground hover:text-destructive"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Basic Config */}
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <label className="block text-sm font-medium mb-1">Model</label>
              <select
                value={config.model}
                onChange={(e) => setConfig({ ...config, model: e.target.value })}
                className="w-full px-3 py-2 border rounded-lg focus:ring-2 focus:ring-ring"
              >
                <option value="yolov11n">YOLOv11n (Fastest)</option>
                <option value="yolov11s">YOLOv11s (Fast)</option>
                <option value="yolov11m">YOLOv11m (Balanced)</option>
                <option value="yolov11l">YOLOv11l (Accurate)</option>
                <option value="yolov11x">YOLOv11x (Most Accurate)</option>
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium mb-1">
                Confidence Threshold: {config.confidence_threshold.toFixed(2)}
              </label>
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={config.confidence_threshold}
                onChange={(e) => setConfig({ ...config, confidence_threshold: parseFloat(e.target.value) })}
                className="w-full"
              />
            </div>

            <div>
              <label className="block text-sm font-medium mb-1">
                IoU Threshold: {config.iou_threshold.toFixed(2)}
              </label>
              <input
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={config.iou_threshold}
                onChange={(e) => setConfig({ ...config, iou_threshold: parseFloat(e.target.value) })}
                className="w-full"
              />
            </div>

            <div>
              <label className="block text-sm font-medium mb-1">
                Max Detections: {config.max_det}
              </label>
              <input
                type="range"
                min="50"
                max="1000"
                step="50"
                value={config.max_det}
                onChange={(e) => setConfig({ ...config, max_det: parseInt(e.target.value) })}
                className="w-full"
              />
            </div>
          </div>

          {/* Advanced Config Toggle */}
          <button
            type="button"
            onClick={() => setShowAdvanced(!showAdvanced)}
            className="text-primary hover:underline flex items-center gap-1"
          >
            {showAdvanced ? 'Hide' : 'Show'} Advanced Options
          </button>

          {/* Advanced Config */}
          {showAdvanced && (
            <div className="border-t pt-6 space-y-6">
              <div>
                <h3 className="font-medium mb-3">Tracking</h3>
                <div className="grid gap-4 md:grid-cols-2">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={config.tracking.enabled}
                      onChange={(e) => setConfig({ ...config, tracking: { ...config.tracking, enabled: e.target.checked } })}
                      className="rounded border-input"
                    />
                    Enable Tracking
                  </label>
                  <div>
                    <label className="block text-sm font-medium mb-1">Track Buffer: {config.tracking.track_buffer}</label>
                    <input
                      type="range"
                      min="10"
                      max="100"
                      value={config.tracking.track_buffer}
                      onChange={(e) => setConfig({ ...config, tracking: { ...config.tracking, track_buffer: parseInt(e.target.value) } })}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="block text-sm font-medium mb-1">Match Threshold: {config.tracking.match_thresh.toFixed(2)}</label>
                    <input
                      type="range"
                      min="0.3"
                      max="0.95"
                      step="0.05"
                      value={config.tracking.match_thresh}
                      onChange={(e) => setConfig({ ...config, tracking: { ...config.tracking, match_thresh: parseFloat(e.target.value) } })}
                      className="w-full"
                    />
                  </div>
                </div>
              </div>

              <div>
                <h3 className="font-medium mb-3">Geo-registration</h3>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={config.geo.enabled}
                    onChange={(e) => setConfig({ ...config, geo: { ...config.geo, enabled: e.target.checked } })}
                    className="rounded border-input"
                  />
                  Enable Geo-registration
                </label>
              </div>

              <div>
                <h3 className="font-medium mb-3">Preprocessing</h3>
                <div className="grid gap-4 md:grid-cols-2">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={config.preprocess.sahi_enabled}
                      onChange={(e) => setConfig({ ...config, preprocess: { ...config.preprocess, sahi_enabled: e.target.checked } })}
                      className="rounded border-input"
                    />
                    SAHI Tiling for Large Images
                  </label>
                  <div>
                    <label className="block text-sm font-medium mb-1">Tile Size: {config.preprocess.tile_size}</label>
                    <input
                      type="range"
                      min="320"
                      max="1280"
                      step="64"
                      value={config.preprocess.tile_size}
                      onChange={(e) => setConfig({ ...config, preprocess: { ...config.preprocess, tile_size: parseInt(e.target.value) } })}
                      className="w-full"
                    />
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Submit */}
          <div className="flex justify-end gap-3 pt-4 border-t">
            <button
              type="button"
              onClick={() => onOpenChange(false)}
              className="btn-secondary"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={files.length === 0 || createMutation.isPending}
              className="btn-primary"
            >
              {createMutation.isPending ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin mr-2" />
                  Creating...
                </>
              ) : (
                'Create Job'
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}