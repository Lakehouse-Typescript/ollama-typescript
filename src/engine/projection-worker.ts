import { workerData } from 'node:worker_threads';
import { listen } from './parallel.js';

listen(workerData);
