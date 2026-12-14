const datasetTemplates: { [key: string]: string } = {
    ideogram4: `
{
  "high_level_description": "",
  "style_description": {
    "aesthetics": "",
    "lighting": "",
    "photo": "",
    "medium": "",
    "color_palette": []
  },
  "compositional_deconstruction": {
    "background": "",
    "elements": [
    ]
  }
}
`,
    grounded_caption: `{"caption":"","masks":[]}`
};

export default datasetTemplates;