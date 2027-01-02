import fs from 'fs';
import path from 'path';
import prisma from '@/server/prisma';
import { defaultDatasetsFolder, defaultDataRoot, defaultModelsFolder, TOOLKIT_ROOT } from '@/paths';
import { defaultTrainFolder } from '@/paths';
import NodeCache from 'node-cache';

const myCache = new NodeCache();

export const flushCache = () => {
  myCache.flushAll();
};

export const getDatasetsRoot = async () => {
  const key = 'DATASETS_FOLDER';
  let datasetsPath = myCache.get(key) as string;
  if (datasetsPath) {
    return datasetsPath;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: 'DATASETS_FOLDER',
    },
  });
  datasetsPath = defaultDatasetsFolder;
  if (row?.value && row.value !== '') {
    datasetsPath = row.value;
  }
  // Strip trailing slashes; the routes' `root + path.sep` prefix checks 403
  // on every file if the stored path ends with a separator.
  datasetsPath = path.resolve(datasetsPath);
  myCache.set(key, datasetsPath);
  return datasetsPath as string;
};

export const getTrainingFolder = async () => {
  const key = 'TRAINING_FOLDER';
  let trainingRoot = myCache.get(key) as string;
  if (trainingRoot) {
    return trainingRoot;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: key,
    },
  });
  trainingRoot = defaultTrainFolder;
  if (row?.value && row.value !== '') {
    trainingRoot = row.value;
  }
  trainingRoot = path.resolve(trainingRoot);
  myCache.set(key, trainingRoot);
  return trainingRoot as string;
};

export const getHFToken = async () => {
  const key = 'HF_TOKEN';
  let token = myCache.get(key) as string;
  if (token) {
    return token;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: key,
    },
  });
  token = '';
  if (row?.value && row.value !== '') {
    token = row.value;
  }
  myCache.set(key, token);
  return token;
};

export const getDataRoot = async () => {
  const key = 'DATA_ROOT';
  let dataRoot = myCache.get(key) as string;
  if (dataRoot) {
    return dataRoot;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: key,
    },
  });
  dataRoot = defaultDataRoot;
  if (row?.value && row.value !== '') {
    dataRoot = row.value;
  }
  dataRoot = path.resolve(dataRoot);
  myCache.set(key, dataRoot);
  return dataRoot;
};

// MODELS_PATH from the toolkit root .env: python jobs load that file, this server does not
const getRootEnvModelsPath = async () => {
  try {
    const text = await fs.promises.readFile(path.join(TOOLKIT_ROOT, '.env'), 'utf8');
    let found = '';
    for (const line of text.split(/\r?\n/)) {
      const m = line.match(/^\s*(?:export\s+)?MODELS_PATH\s*=\s*(.*)$/);
      if (!m) continue;
      const value = m[1].trim();
      const quoted = value.match(/^(['"])(.*)\1/);
      found = quoted ? quoted[2] : value.replace(/\s+#.*$/, '').trim();
    }
    return found;
  } catch {
    return '';
  }
};

// MODELS_PATH as a job resolves it: env, then the setting, then the root .env, then <toolkit>/models
export const getModelsPath = async () => {
  if (process.env.MODELS_PATH && process.env.MODELS_PATH.trim() !== '') return process.env.MODELS_PATH;
  const row = await prisma.settings.findFirst({ where: { key: 'MODELS_PATH' } });
  if (row?.value && row.value !== '' && row.value !== defaultModelsFolder) return row.value;
  return (await getRootEnvModelsPath()) || defaultModelsFolder;
};
