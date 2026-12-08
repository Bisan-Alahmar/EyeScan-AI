// change this URL to the deployed HTTPS API origin, without a trailing slash.
export const API_BASE = 'http://localhost:8000';
// Enable temporary local access when the API is unavailable.
export const DEMO_MODE = false;
// change these paths to match your actual API routes.
export const ENDPOINTS = { login: '/auth/login', register: '/auth/register', predict: '/predict', logout: '/auth/logout', session: '/auth/me', history: '/history' };
// multipart field name expected by the prediction endpoint.
export const IMAGE_FIELD = 'file';
