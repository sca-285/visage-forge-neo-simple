def preload(parser):
    parser.add_argument(
        "--visage-simple-models-dir",
        type=str,
        default=None,
        help="Folder for Visage ONNX models and face models (default: models/visage)",
    )
