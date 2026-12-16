'use client';

import { useState } from 'react';
import { Eye, MapPin, Video, Download, Trash2, MoreVertical, AlertCircle, Loader2 } from 'lucide-react';
import { JobResponse } from '@/types/api';
import { formatDate, formatDuration, formatNumber, getStatusColor, cn } from '@/lib/utils';
import { api } from '@/lib/api';
import { useMutation, useQueryClient } from '@tanstack/react-query';

interface JobCardProps {
  job: JobResponse;
  onRefresh: () => void;
}

export function JobCard({ job, onRefresh }: JobCardProps) {
  const queryClient = useQueryClient();
  const [showMenu, setShowMenu] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  const deleteMutation = useMutation({
    mutationFn: () => api.jobs.delete(job.job_id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
      onRefresh();
    },
    onError: (error) => {
      console.error('Failed to delete job:', error);
      alert('Failed to delete job');
    },
  });

  const handleDelete = async () => {
    if (confirm(`Delete job ${job.job_id.slice(0, 8)}? This cannot be undone.`)) {
      setIsDeleting(true);
      await deleteMutation.mutateAsync();
      setIsDeleting(false);
    }
  };

  const handleExport = async (format: 'geojson' | 'coco' | 'csv') => {
    try {
      const blob = await api.jobs.export(job.job_id, format);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `job_${job.job_id.slice(0, 8)}.${format}`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (error) {
      console.error('Export failed:', error);
      alert('Export failed');
    }
  };

  const stats = job.stats || {};
  const framesProcessed = stats.frames_processed || 0;
  const detectionsCount = stats.detections_count || 0;
  const tracksCount = stats.tracks_count || 0;
  const processingTime = stats.processing_time_sec || 0;

  return (
    <div className="bg-card border rounded-xl p-5 transition-shadow hover:shadow-lg">
      {/* Header */}
      <div className="flex items-start justify-between mb-4">
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1">
            <code className="text-sm font-mono text-muted-foreground">
              {job.job_id.slice(0, 8)}...
            </code>
            <span className={cn('px-2 py-0.5 text-xs font-medium rounded-full border', getStatusColor(job.status))}>
              {job.status}
            </span>
          </div>
          <p className="text-xs text-muted-foreground truncate">
            Created {formatDate(job.created_at)}
          </p>
        </div>
        <div className="relative">
          <button
            onClick={() => setShowMenu(!showMenu)}
            className="p-1 rounded-lg hover:bg-accent text-muted-foreground transition-colors"
            aria-label="More options"
          >
            <MoreVertical className="h-4 w-4" />
          </button>
          {showMenu && (
            <>
              <div className="fixed inset-0 z-10" onClick={() => setShowMenu(false)} />
              <div className="fixed right-6 top-20 z-20 bg-popover border rounded-lg shadow-lg py-1 min-w-[160px]">
                <button
                  onClick={() => window.open(`/jobs/${job.job_id}`, '_blank')}
                  className="flex w-full items-center gap-2 px-4 py-2 text-sm hover:bg-accent"
                >
                  <Eye className="h-4 w-4" />
                  View Details
                </button>
                <button
                  onClick={() => handleExport('geojson')}
                  className="flex w-full items-center gap-2 px-4 py-2 text-sm hover:bg-accent"
                >
                  <Download className="h-4 w-4" />
                  Export GeoJSON
                </button>
                <button
                  onClick={() => handleExport('csv')}
                  className="flex w-full items-center gap-2 px-4 py-2 text-sm hover:bg-accent"
                >
                  <Download className="h-4 w-4" />
                  Export CSV
                </button>
                <hr className="my-1 border-border" />
                <button
                  onClick={handleDelete}
                  disabled={isDeleting || deleteMutation.isPending}
                  className="flex w-full items-center gap-2 px-4 py-2 text-sm text-destructive hover:bg-accent"
                >
                  <Trash2 className="h-4 w-4" />
                  {isDeleting || deleteMutation.isPending ? 'Deleting...' : 'Delete Job'}
                </button>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Progress / Stats */}
      {job.status === 'PROCESSING' && (
        <div className="mb-4">
          <div className="flex items-center justify-between text-xs mb-1">
            <span className="text-muted-foreground">Processing</span>
            <span className="font-mono">{framesProcessed} frames</span>
          </div>
          <div className="h-2 bg-secondary rounded-full overflow-hidden">
            <div
              className="h-full bg-primary transition-all duration-300"
              style={{ width: Math.min(100, (framesProcessed / 100) * 100) + '%' }}
            />
          </div>
        </div>
      )}

      {/* Stats Grid */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <div className="bg-muted/50 rounded-lg p-3">
          <p className="text-xs text-muted-foreground">Frames</p>
          <p className="font-mono text-lg">{formatNumber(framesProcessed)}</p>
        </div>
        <div className="bg-muted/50 rounded-lg p-3">
          <p className="text-xs text-muted-foreground">Detections</p>
          <p className="font-mono text-lg text-primary">{formatNumber(detectionsCount)}</p>
        </div>
        <div className="bg-muted/50 rounded-lg p-3">
          <p className="text-xs text-muted-foreground">Tracks</p>
          <p className="font-mono text-lg text-blue-600">{formatNumber(tracksCount)}</p>
        </div>
        <div className="bg-muted/50 rounded-lg p-3">
          <p className="text-xs text-muted-foreground">Time</p>
          <p className="font-mono text-lg">{formatDuration(processingTime)}</p>
        </div>
      </div>

      {/* Error */}
      {job.status === 'FAILED' && job.error_message && (
        <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg">
          <div className="flex items-start gap-2">
            <AlertCircle className="h-4 w-4 text-red-600 mt-0.5 flex-shrink-0" />
            <p className="text-sm text-red-700">{job.error_message}</p>
          </div>
        </div>
      )}

      {/* Actions */}
      <div className="flex items-center gap-2 pt-3 border-t">
        <button
          onClick={() => window.open(`/jobs/${job.job_id}`, '_blank')}
          className="flex-1 btn-secondary flex items-center justify-center gap-2"
        >
          <Eye className="h-4 w-4" />
          View
        </button>
        <button
          onClick={() => handleExport('geojson')}
          className="btn-secondary flex items-center justify-center gap-2"
          title="Export GeoJSON"
        >
          <MapPin className="h-4 w-4" />
        </button>
        {job.source_type === 'UPLOAD' && (
          <button
            className="btn-secondary flex items-center justify-center gap-2"
            title="Video"
          >
            <Video className="h-4 w-4" />
          </button>
        )}
      </div>
    </div>
  );
}