import { app } from '../../scripts/app.js'
import { ExifReader } from './lib/exif-reader.js' // https://github.com/mattiasw/ExifReader v4.26.2

const SETTING_CATEGORY_NAME = "Image Saver";
const SETTING_SECTION_FILE_HANDLING = "File Handling";

async function readJxlExif(file) {
    for (let pos = 0; pos + 8 <= file.size;) {
        const header = new DataView(await file.slice(pos, pos + 16).arrayBuffer());
        let size = header.getUint32(0);
        let headerSize = 8;
        if (size === 1) {
            if (header.byteLength < 16) break;
            size = Number(header.getBigUint64(8));
            headerSize = 16;
        } else if (size === 0) {
            size = file.size - pos;
        }
        if (size < headerSize || size > file.size - pos) break;
        if (header.getUint32(4) === 0x45786966) { // Exif
            const payload = pos + headerSize;
            if (size < headerSize + 12) break;
            const offset = new DataView(await file.slice(payload, payload + 4).arrayBuffer());
            const start = payload + 4 + offset.getUint32(0);
            const length = pos + size - start;
            if (length < 8 || length > 0xffffffff - 13) break;

            // The bundled ExifReader needs a container. A WebP EXIF chunk can hold workflows over 64 KiB.
            const riff = new DataView(new ArrayBuffer(20 + length + length % 2));
            riff.setUint32(0, 0x52494646); // RIFF
            riff.setUint32(4, riff.byteLength - 8, true);
            riff.setUint32(8, 0x57454250); // WEBP
            riff.setUint32(12, 0x45584946); // EXIF
            riff.setUint32(16, length, true);
            const tiff = await file.slice(start, pos + size).arrayBuffer();
            new Uint8Array(riff.buffer, 20, length).set(new Uint8Array(tiff));
            return ExifReader.load(riff.buffer);
        }
        pos += size;
    }
    return {};
}

app.registerExtension({
    name: "ComfyUI-Image-Saver",
    settings: [
        {
            id: "ImageSaver.HandleImageWorkflowDrop",
            name: "Use a custom file drop handler to load workflows from JPEG, WEBP and JXL files",
            type: "boolean",
            defaultValue: true,
            category: [SETTING_CATEGORY_NAME, SETTING_SECTION_FILE_HANDLING, "Custom File Drop Handler"],
            tooltip:
                "Use a custom file handler for dropped JPEG, WEBP and JXL files.\n" +
                "This is needed to load embedded workflows.\n" +
                "Only disable this if it interferes with another extension's file drop handler.",
        },
    ],
    async setup() {
        // Save original function, reassign to our own handler
        const handleFileOriginal = app.handleFile;
        app.handleFile = async function (file) {
            const isJxl = file.type === "image/jxl" || /\.jxl$/i.test(file.name);
            if (app.ui.settings.getSettingValue("ImageSaver.HandleImageWorkflowDrop") && (file.type === "image/jpeg" || file.type === "image/webp" || isJxl)) {
                try {
                    const exifTags = isJxl ? await readJxlExif(file) : await ExifReader.load(file);

                    const workflowString = "workflow:";
                    const promptString = "prompt:";
                    let workflow;
                    let prompt;
                    // Search Exif tag data for workflow and prompt
                    Object.values(exifTags).some(value => {
                        try {
                            const description = `${value.description}`;
                            if (workflow === undefined && description.slice(0, workflowString.length).toLowerCase() === workflowString) {
                                workflow = JSON.parse(description.slice(workflowString.length));
                            } else if (prompt === undefined && description.slice(0, promptString.length).toLowerCase() === promptString) {
                                prompt = JSON.parse(description.slice(promptString.length));
                            }
                        } catch (error) {
                            if (!(error instanceof SyntaxError)) {
                                console.error(`ComfyUI-Image-Saver: Error reading Exif value: ${error}`);
                            }
                        }

                        return workflow !== undefined;
                    });

                    if (workflow !== undefined) {
                        // Remove file extension
                        let filename = file.name;
                        let dot = filename.lastIndexOf('.');
                        if (dot !== -1) {
                            filename = filename.slice(0, dot);
                        }

                        app.loadGraphData(workflow, true, true, filename);
                        return;
                    } else if (prompt !== undefined) {
                        app.loadApiJson(prompt);
                        return;
                    }
                } catch (error) {
                    console.error(`ComfyUI-Image-Saver: Error parsing Exif: ${error}`);
                }
            }

            // Fallback to original function
            handleFileOriginal.call(this, file);
        }
    },
})