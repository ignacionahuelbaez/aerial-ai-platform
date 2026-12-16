'use client';

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Plus, Search, Filter, Download, MoreVertical, Trash2, Eye, MapPin, Video } from 'lucide-react';
import { JobListResponse, JobResponse, JobStatus } from '@/lib/api';
import { JobCard } from '@/components/jobs/JobCard';
import { JobCreateModal } from '@/components/jobs/JobCreateModal';
import { api } from '@/lib/api';
import { cn } from '@/lib/utils';

export default function JobsPage() {
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [showCreateModal, setShowCreateModal] = useState(false);

  const { data: jobsResponse, isLoading, error, refetch } = useQuery({
    queryKey: ['jobs', search, statusFilter],
    queryFn: () => api.jobs.list({ search, status: statusFilter !== 'all' ? statusFilter : undefined }),
    refetchInterval: 5000,
  });

  const statusColors: Record<JobStatus, string> = {
    PENDING: 'bg-yellow-100 text-yellow-800',
    QUEUED: 'bg-blue-100 text-blue-800',
    PROCESSING: 'bg-purple-100 text-purple-800',
    COMPLETED: 'bg-green-100 text-green-800',
    FAILED: 'bg-red-100 text-red-800',
    CANCELLED: 'bg-gray-100 text-gray-800',
  };

  if (isLoading) {
    return (
      <div className="flex h-screen items-center justify-center">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-screen items-center justify-center">
        <div className="text-center">
          <h2 className="text-xl font-semibold text-destructive">Failed to load jobs</h2>
          <button
            onClick={() => refetch()}
            className="mt-4 btn-primary"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  const jobs = jobsResponse?.jobs || [];
  const total = jobsResponse?.total || 0;

  return (
    <div className="h-screen flex flex-col">
      {/* Header */}
      <header className="border-b bg-card px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <h1 className="text-2xl font-bold">Aerial AI Platform</h1>
          <span className="text-muted-foreground">Jobs</span>
        </div>
        <div className="flex items-center gap-4">
          <JobCreateModal onOpenChange={setShowCreateModal} />
          <button
            onClick={() => setShowCreateModal(true)}
            className="btn-primary"
          >
            <Plus className="h-4 w-4 mr-2" />
            New Job
          </button>
        </div>
      </header>

      {/* Toolbar */}
      <div className="border-b bg-card/50 px-6 py-3 flex flex-wrap items-center gap-4">
        <div className="relative flex-1 max-w-md">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
          <input
            type="text"
            placeholder="Search jobs..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-10 pr-4 py-2 border rounded-md bg-background focus:ring-2 focus:ring-ring"
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="px-4 py-2 border rounded-md bg-background focus:ring-2 focus:ring-ring"
        >
          <option value="all">All Status</option>
          <option value="PENDING">Pending</option>
          <option value="QUEUED">Queued</option>
          <option value="PROCESSING">Processing</option>
          <option value="COMPLETED">Completed</option>
          <option value="FAILED">Failed</option>
          <option value="CANCELLED">Cancelled</option>
        </select>
        <span className="text-sm text-muted-foreground ml-auto">
          {total} job{total !== 1 ? 's' : ''}
        </span>
      </div>

      {/* Jobs List */}
      <div className="flex-1 overflow-auto p-6">
        {jobs.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-64 text-center">
            <Video className="h-16 w-16 text-muted-foreground/50 mb-4" />
            <h3 className="text-lg font-medium text-muted-foreground">
              {search || statusFilter !== 'all' ? 'No jobs found' : 'No jobs yet'}
            </h3>
            <p className="text-muted-foreground mt-1">
              {search || statusFilter !== 'all'
                ? 'Try adjusting your filters'
                : 'Create your first job to start processing aerial imagery'}
            </p>
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {jobs.map((job) => (
              <JobCard key={job.job_id} job={job} onRefresh={refetch} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}