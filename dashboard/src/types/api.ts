export type JobStatus = 
  | 'PENDING' 
  | 'QUEUED' 
  | 'PROCESSING' 
  | 'COMPLETED' 
  | 'FAILED' 
  | 'CANCELLED';

export type EventType = 
  | 'DETECTION_NEW' 
  | 'TRACK_START' 
  | 'TRACK_UPDATE' 
  | 'TRACK_LOST' 
  | 'ZONE_ENTER' 
  | 'ZONE_EXIT' 
  | 'ATTRIBUTE_CHANGE' 
  | 'ERROR';

export type TrackState = 'ACTIVE' | 'LOST' | 'REMOVED';

export type ExportFormat = 'geojson' | 'coco' | 'csv' | 'parquet';

export interface JobConfig {
  model: string;
  confidence_threshold: number;
  iou_threshold: number;
  max_det: number;
  classes: number[] | null;
  tracking: Record<string, any>;
  geo: Record<string, any>;
  preprocess: Record<string, any>;
  output: Record<string, any>;
}

export interface JobCreate {
  config: JobConfig;
  source_type: string;
}

export interface JobResponse {
  job_id: string;
  status: JobStatus;
  config: Record<string, any>;
  stats: Record<string, any>;
  source_type: string | null;
  source_uri: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface JobListResponse {
  jobs: JobResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface GeoLocation {
  lat: number;
  lon: number;
  alt: number;
  uncertainty_m: number | null;
}

export interface DetectionResponse {
  detection_id: string;
  frame_id: string;
  track_id: string | null;
  class_name: string;
  class_id: number;
  confidence: number;
  bbox: BoundingBox;
  geo_location: GeoLocation | null;
  attributes: Record<string, any>;
  created_at: string;
}

export interface TrackResponse {
  track_id: string;
  job_id: string | null;
  stream_id: string | null;
  class_name: string;
  state: TrackState;
  trajectory: Record<string, any> | null;
  start_time: string | null;
  last_update: string | null;
  metadata: Record<string, any>;
}

export interface EventResponse {
  event_id: string;
  event_type: EventType;
  job_id: string | null;
  track_id: string | null;
  zone_id: string | null;
  detection_snapshot: Record<string, any> | null;
  metadata: Record<string, any>;
  timestamp_ns: number;
  created_at: string;
}

export interface ZoneResponse {
  zone_id: string;
  name: string;
  geometry: Record<string, any>;
  zone_type: string;
  metadata: Record<string, any>;
  created_at: string;
  updated_at: string;
}

export interface StreamResponse {
  stream_id: string;
  name: string;
  source_url: string;
  source_type: string;
  status: string;
  created_at: string;
}

export interface ModelInfo {
  name: string;
  path: string;
  backend: string;
  device: string;
  loaded: boolean;
  classes: string[];
  input_shape: number[];
}