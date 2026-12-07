import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { getDatasetsRoot } from '@/server/settings';
import {
  captionWords,
  formatBoxesFile,
  parseBoxesFile,
  parseGroundedCaption,
  remapMasks,
} from '@/helpers/groundedCaption';

const readText = (p: string) => fs.promises.readFile(p, 'utf-8').catch(() => null);

export async function POST(request: Request) {
  try {
    const body = await request.json();
    // boxes: the content of the caption's boxes file (image.txt -> image.boxes.txt),
    // sent by an editor that has the masks. removeBoxes: delete that file
    const { caption, ext, boxes, removeBoxes } = body;
    let datasetsPath = await getDatasetsRoot();
    if (typeof body.imgPath !== 'string') {
      return NextResponse.json({ error: 'Invalid image path' }, { status: 400 });
    }
    // resolve so `..` segments collapse before the containment check
    const imgPath = path.resolve(body.imgPath);
    // make sure the dataset path is in the image path
    if (!imgPath.startsWith(datasetsPath + path.sep)) {
      return NextResponse.json({ error: 'Invalid image path' }, { status: 400 });
    }

    // if img doesnt exist, ignore
    try {
      await fs.promises.access(imgPath);
    } catch {
      return NextResponse.json({ error: 'Image does not exist' }, { status: 404 });
    }

    // check for caption (default extension txt)
    const captionExt = ((ext || 'txt') as string).replace(/^\.+/, '').trim() || 'txt';
    const stem = imgPath.replace(/\.[^/.]+$/, '');
    const captionPath = path.resolve(stem + '.' + captionExt);
    const boxesPath = path.resolve(stem + '.boxes.' + captionExt);
    // ext is caller supplied; the file written must stay in the dataset root
    if (/[\\/]/.test(captionExt) || !captionPath.startsWith(datasetsPath + path.sep)) {
      return NextResponse.json({ error: 'Invalid caption extension' }, { status: 400 });
    }
    const oldBoxes = await readText(boxesPath);
    let newBoxes: string | null = null;
    if (removeBoxes) {
      // nothing to write
    } else if (typeof boxes === 'string') {
      // with no masks a boxes file is kept, not made
      if (boxes.trim() !== '' || oldBoxes !== null) newBoxes = boxes;
    } else if (oldBoxes && oldBoxes.trim() !== '') {
      // only the caption was edited: its masks follow the words
      const oldText = (await readText(captionPath)) ?? '';
      const oldCaption = parseGroundedCaption(oldText)?.caption ?? oldText;
      newBoxes = formatBoxesFile(remapMasks(captionWords(oldCaption), captionWords(`${caption}`), parseBoxesFile(oldBoxes)));
    }
    // save caption to file
    await fs.promises.writeFile(captionPath, caption);
    if (removeBoxes) await fs.promises.rm(boxesPath, { force: true });
    else if (newBoxes !== null) await fs.promises.writeFile(boxesPath, newBoxes);

    return NextResponse.json({ success: true });
  } catch (error) {
    return NextResponse.json({ error: 'Failed to create dataset' }, { status: 500 });
  }
}
