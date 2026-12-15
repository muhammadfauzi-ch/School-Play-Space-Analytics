from __future__ import annotations

"""Build a local ROI annotator; generated HTML embeds restricted camera frames."""

from pathlib import Path
import argparse
import base64
import hashlib
import json
SCHEMA_VERSION = '2.0'



def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]



def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()



def image_to_data_uri(image_path: Path) -> str:
    """Embed a reference image directly into the HTML file."""
    mime_types = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}
    suffix = image_path.suffix.lower()
    if suffix not in mime_types:
        raise ValueError('Reference image must be JPG, JPEG, PNG, or WEBP.')
    encoded = base64.b64encode(image_path.read_bytes()).decode('ascii')
    return f'data:{mime_types[suffix]};base64,{encoded}'



def build_html(image_data_uri: str, metadata: dict) -> str:
    """Create standalone browser ROI annotator HTML."""
    metadata_json = json.dumps(metadata, ensure_ascii=False)
    html = r"""
<!DOCTYPE html>
<html lang="en">

<head>
<meta charset="UTF-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1.0"
>

<title>School CCTV ROI Annotator v2</title>

<style>
    * {
        box-sizing: border-box;
    }

    body {
        margin: 0;
        font-family: Arial, Helvetica, sans-serif;
        background: #f4f4f4;
        color: #222;
    }

    .header {
        position: sticky;
        top: 0;
        z-index: 20;
        padding: 14px 18px;
        background: white;
        border-bottom: 1px solid #cccccc;
    }

    h1 {
        margin: 0 0 5px 0;
        font-size: 20px;
    }

    .metadata {
        color: #555;
        font-size: 13px;
        line-height: 1.5;
    }

    .toolbar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-top: 12px;
    }

    button,
    select {
        padding: 8px 11px;
        border: 1px solid #999;
        border-radius: 5px;
        background: white;
        font-size: 13px;
        cursor: pointer;
    }

    button:hover {
        background: #eeeeee;
    }

    .primary {
        font-weight: bold;
    }

    .main {
        padding: 14px;
    }

    .status-panel {
        padding: 12px;
        margin-bottom: 12px;
        background: white;
        border: 1px solid #cccccc;
        border-radius: 6px;
        font-size: 13px;
        line-height: 1.6;
    }

    .canvas-wrapper {
        max-height: calc(100vh - 300px);
        overflow: auto;
        background: #222;
        border-radius: 6px;
    }

    canvas {
        display: block;
        max-width: 100%;
        height: auto;
        margin: auto;
        cursor: crosshair;
    }

    .legend,
    .instructions,
    .qc-panel {
        margin-top: 12px;
        padding: 12px;
        background: white;
        border: 1px solid #cccccc;
        border-radius: 6px;
        font-size: 13px;
        line-height: 1.55;
    }

    .legend {
        display: flex;
        flex-wrap: wrap;
        gap: 15px;
    }

    .legend-item {
        display: flex;
        gap: 6px;
        align-items: center;
    }

    .swatch {
        width: 18px;
        height: 18px;
        border: 2px solid #333;
    }

    .pass {
        color: #187a27;
        font-weight: bold;
    }

    .warn {
        color: #a65b00;
        font-weight: bold;
    }

    .fail {
        color: #b00020;
        font-weight: bold;
    }

    .small {
        color: #666;
        font-size: 12px;
    }

    .qc-row {
        margin: 3px 0;
    }
</style>
</head>

<body>

<div class="header">

    <h1>
        School CCTV Spatial ROI Annotator v2
    </h1>

    <div
        id="metadataText"
        class="metadata"
    ></div>

    <div class="toolbar">

        <label>
            Zone:
        </label>

        <select id="zoneSelect"></select>

        <label>
            Polygon:
        </label>

        <select id="polygonSelect"></select>

        <button id="newPolygonButton">
            + New Polygon
        </button>

        <button id="closeButton">
            Close Polygon
        </button>

        <button id="undoButton">
            Undo
        </button>

        <button id="resetPolygonButton">
            Reset Polygon
        </button>

        <button id="deletePolygonButton">
            Delete Polygon
        </button>

        <button id="validateButton">
            Run QC
        </button>

        <button
            id="saveJsonButton"
            class="primary"
        >
            Save ROI JSON
        </button>

        <button
            id="savePreviewButton"
            class="primary"
        >
            Save Preview PNG
        </button>

    </div>

</div>

<div class="main">

    <div class="status-panel">
        <div id="activeStatus"></div>
        <div id="requiredStatus"></div>
    </div>

    <div class="canvas-wrapper">
        <canvas id="canvas"></canvas>
    </div>

    <div
        class="legend"
        id="legend"
    ></div>

    <div
        class="qc-panel"
        id="qcPanel"
    >
        QC has not been run yet.
    </div>

    <div class="instructions">

        <strong>Recommended workflow</strong><br><br>

        1. Draw one polygon at a time by left-clicking boundary points.<br>
        2. Click <strong>Close Polygon</strong> when finished.<br>
        3. If the same zone has another disconnected area,
           click <strong>+ New Polygon</strong>.<br>
        4. Do not connect physically separated areas with one polygon.<br>
        5. Run <strong>Run QC</strong> before saving.<br>
        6. Save both JSON and Preview PNG.<br><br>

        <strong>Spatial meaning:</strong><br>
        analysis_area = all valid observable study floor space.<br>
        intervention_zone = floor-space directly associated with
        the renovation/design intervention.<br>
        edge_circulation_zone = peripheral circulation,
        access, transition, or edge-use space.<br>
        exclude_zone = invalid space such as parking,
        vehicles, fixed obstructions, or non-study areas.<br><br>

        <span class="small">
        Intervention and circulation polygons must fall inside the
        analysis area. Exclude polygons may overlap any zone because
        exclusion has highest priority.
        </span>

    </div>

</div>


<script>

const META = __META_JSON__;

const IMAGE_DATA_URI =
    "__IMAGE_DATA_URI__";


const ZONES = [

    {
        name: "analysis_area",
        label: "Analysis Area",
        stroke: "rgb(0, 210, 255)",
        fill: "rgba(0, 210, 255, 0.12)",
        required: true
    },

    {
        name: "intervention_zone",
        label: "Intervention Zone",
        stroke: "rgb(0, 220, 70)",
        fill: "rgba(0, 220, 70, 0.18)",
        required: true
    },

    {
        name: "edge_circulation_zone",
        label: "Edge / Circulation Zone",
        stroke: "rgb(255, 165, 0)",
        fill: "rgba(255, 165, 0, 0.18)",
        required: true
    },

    {
        name: "exclude_zone",
        label: "Exclude Zone",
        stroke: "rgb(255, 50, 50)",
        fill: "rgba(255, 50, 50, 0.20)",
        required: false
    }

];


const roi = {};

for (const zone of ZONES) {

    roi[zone.name] = [
        {
            points: [],
            closed: false
        }
    ];

}


const canvas =
    document.getElementById(
        "canvas"
    );

const ctx =
    canvas.getContext(
        "2d"
    );

const zoneSelect =
    document.getElementById(
        "zoneSelect"
    );

const polygonSelect =
    document.getElementById(
        "polygonSelect"
    );

const activeStatus =
    document.getElementById(
        "activeStatus"
    );

const requiredStatus =
    document.getElementById(
        "requiredStatus"
    );

const qcPanel =
    document.getElementById(
        "qcPanel"
    );

const image =
    new Image();


function getZoneDefinition(
    zoneName
) {

    return ZONES.find(
        zone => zone.name === zoneName
    );

}


function currentZoneName() {

    return zoneSelect.value;

}


function currentPolygonIndex() {

    return Number(
        polygonSelect.value
    );

}


function currentPolygon() {

    return roi[
        currentZoneName()
    ][
        currentPolygonIndex()
    ];

}


function updateMetadata() {

    document.getElementById(
        "metadataText"
    ).innerHTML =

        "<strong>School:</strong> " +
        META.school_id +

        " &nbsp; | &nbsp; " +

        "<strong>Location:</strong> " +
        META.location_id +

        " &nbsp; | &nbsp; " +

        "<strong>Condition:</strong> " +
        META.condition +

        " &nbsp; | &nbsp; " +

        "<strong>Camera:</strong> " +
        META.camera_view_id;

}


function refreshPolygonSelect() {

    const zoneName =
        currentZoneName();

    const polygons =
        roi[zoneName];

    const previous =
        Math.min(
            currentPolygonIndex(),
            polygons.length - 1
        );

    polygonSelect.innerHTML =
        "";

    polygons.forEach(
        (polygon, index) => {

            const option =
                document.createElement(
                    "option"
                );

            option.value =
                String(index);

            option.textContent =
                "Polygon " +
                String(index + 1) +
                (
                    polygon.closed
                    ? " [closed]"
                    : " [open]"
                );

            polygonSelect.appendChild(
                option
            );

        }
    );

    polygonSelect.value =
        String(
            Math.max(
                0,
                previous
            )
        );

}


function polygonArea(
    points
) {

    if (
        points.length < 3
    ) {
        return 0;
    }

    let area = 0;

    for (
        let i = 0;
        i < points.length;
        i++
    ) {

        const j =
            (
                i + 1
            ) %
            points.length;

        area +=
            points[i].x *
            points[j].y;

        area -=
            points[j].x *
            points[i].y;

    }

    return (
        Math.abs(area) /
        2
    );

}


function orientation(
    a,
    b,
    c
) {

    const value =
        (
            b.y - a.y
        ) *
        (
            c.x - b.x
        )
        -
        (
            b.x - a.x
        ) *
        (
            c.y - b.y
        );

    if (
        Math.abs(value) <
        1e-9
    ) {
        return 0;
    }

    return (
        value > 0
        ? 1
        : 2
    );

}


function onSegment(
    a,
    b,
    c
) {

    return (
        b.x <= Math.max(
            a.x,
            c.x
        ) &&
        b.x >= Math.min(
            a.x,
            c.x
        ) &&
        b.y <= Math.max(
            a.y,
            c.y
        ) &&
        b.y >= Math.min(
            a.y,
            c.y
        )
    );

}


function segmentsIntersect(
    p1,
    q1,
    p2,
    q2
) {

    const o1 =
        orientation(
            p1,
            q1,
            p2
        );

    const o2 =
        orientation(
            p1,
            q1,
            q2
        );

    const o3 =
        orientation(
            p2,
            q2,
            p1
        );

    const o4 =
        orientation(
            p2,
            q2,
            q1
        );

    if (
        o1 !== o2 &&
        o3 !== o4
    ) {
        return true;
    }

    if (
        o1 === 0 &&
        onSegment(
            p1,
            p2,
            q1
        )
    ) {
        return true;
    }

    if (
        o2 === 0 &&
        onSegment(
            p1,
            q2,
            q1
        )
    ) {
        return true;
    }

    if (
        o3 === 0 &&
        onSegment(
            p2,
            p1,
            q2
        )
    ) {
        return true;
    }

    if (
        o4 === 0 &&
        onSegment(
            p2,
            q1,
            q2
        )
    ) {
        return true;
    }

    return false;

}


function polygonSelfIntersects(
    points
) {

    if (
        points.length < 4
    ) {
        return false;
    }

    const n =
        points.length;

    for (
        let i = 0;
        i < n;
        i++
    ) {

        const a1 =
            points[i];

        const a2 =
            points[
                (
                    i + 1
                ) %
                n
            ];

        for (
            let j = i + 1;
            j < n;
            j++
        ) {

            if (
                Math.abs(i - j)
                <= 1
            ) {
                continue;
            }

            if (
                i === 0 &&
                j === n - 1
            ) {
                continue;
            }

            const b1 =
                points[j];

            const b2 =
                points[
                    (
                        j + 1
                    ) %
                    n
                ];

            if (
                segmentsIntersect(
                    a1,
                    a2,
                    b1,
                    b2
                )
            ) {
                return true;
            }

        }

    }

    return false;

}


function pointInPolygon(
    point,
    polygon
) {

    let inside =
        false;

    const points =
        polygon.points;

    if (
        points.length < 3
    ) {
        return false;
    }

    for (
        let i = 0,
            j = points.length - 1;
        i < points.length;
        j = i++
    ) {

        const xi =
            points[i].x;

        const yi =
            points[i].y;

        const xj =
            points[j].x;

        const yj =
            points[j].y;

        const intersect =
            (
                (
                    yi > point.y
                ) !==
                (
                    yj > point.y
                )
            )
            &&
            (
                point.x <
                (
                    (
                        xj - xi
                    ) *
                    (
                        point.y - yi
                    )
                    /
                    (
                        yj - yi +
                        1e-12
                    )
                )
                +
                xi
            );

        if (
            intersect
        ) {
            inside =
                !inside;
        }

    }

    return inside;

}


function pointInsideAnalysisUnion(
    point
) {

    return roi[
        "analysis_area"
    ].some(
        polygon =>
            polygon.closed &&
            pointInPolygon(
                point,
                polygon
            )
    );

}


function polygonInsideAnalysis(
    polygon
) {

    if (
        !polygon.closed ||
        polygon.points.length < 3
    ) {
        return false;
    }

    /*
    Check vertices.
    */

    for (
        const point
        of polygon.points
    ) {

        if (
            !pointInsideAnalysisUnion(
                point
            )
        ) {
            return false;
        }

    }

    /*
    Sample every polygon edge.
    This detects most cases where a segment leaves
    a concave analysis-area boundary even if its
    endpoints remain inside.
    */

    const samplesPerEdge =
        20;

    for (
        let i = 0;
        i < polygon.points.length;
        i++
    ) {

        const a =
            polygon.points[i];

        const b =
            polygon.points[
                (
                    i + 1
                ) %
                polygon.points.length
            ];

        for (
            let sample = 0;
            sample <= samplesPerEdge;
            sample++
        ) {

            const ratio =
                sample /
                samplesPerEdge;

            const point = {
                x:
                    a.x +
                    (
                        b.x - a.x
                    ) *
                    ratio,

                y:
                    a.y +
                    (
                        b.y - a.y
                    ) *
                    ratio
            };

            if (
                !pointInsideAnalysisUnion(
                    point
                )
            ) {
                return false;
            }

        }

    }

    return true;

}


function polygonsOverlap(
    polygonA,
    polygonB
) {

    if (
        !polygonA.closed ||
        !polygonB.closed
    ) {
        return false;
    }

    for (
        const point
        of polygonA.points
    ) {

        if (
            pointInPolygon(
                point,
                polygonB
            )
        ) {
            return true;
        }

    }

    for (
        const point
        of polygonB.points
    ) {

        if (
            pointInPolygon(
                point,
                polygonA
            )
        ) {
            return true;
        }

    }

    for (
        let i = 0;
        i < polygonA.points.length;
        i++
    ) {

        const a1 =
            polygonA.points[i];

        const a2 =
            polygonA.points[
                (
                    i + 1
                ) %
                polygonA.points.length
            ];

        for (
            let j = 0;
            j < polygonB.points.length;
            j++
        ) {

            const b1 =
                polygonB.points[j];

            const b2 =
                polygonB.points[
                    (
                        j + 1
                    ) %
                    polygonB.points.length
                ];

            if (
                segmentsIntersect(
                    a1,
                    a2,
                    b1,
                    b2
                )
            ) {
                return true;
            }

        }

    }

    return false;

}


function drawPolygon(
    zoneDefinition,
    polygon,
    polygonIndex
) {

    if (
        polygon.points.length === 0
    ) {
        return;
    }

    ctx.beginPath();

    ctx.moveTo(
        polygon.points[0].x,
        polygon.points[0].y
    );

    for (
        let index = 1;
        index <
        polygon.points.length;
        index++
    ) {

        ctx.lineTo(
            polygon.points[index].x,
            polygon.points[index].y
        );

    }

    if (
        polygon.closed &&
        polygon.points.length >= 3
    ) {

        ctx.closePath();

        ctx.fillStyle =
            zoneDefinition.fill;

        ctx.fill();

    }

    ctx.strokeStyle =
        zoneDefinition.stroke;

    ctx.lineWidth =
        4;

    ctx.stroke();


    polygon.points.forEach(
        (
            point,
            index
        ) => {

            ctx.beginPath();

            ctx.arc(
                point.x,
                point.y,
                5,
                0,
                Math.PI * 2
            );

            ctx.fillStyle =
                zoneDefinition.stroke;

            ctx.fill();

            ctx.font =
                "16px Arial";

            ctx.lineWidth =
                3;

            ctx.strokeStyle =
                "black";

            ctx.fillStyle =
                "white";

            const label =
                String(
                    index + 1
                );

            ctx.strokeText(
                label,
                point.x + 7,
                point.y - 7
            );

            ctx.fillText(
                label,
                point.x + 7,
                point.y - 7
            );

        }
    );


    if (
        polygon.closed &&
        polygon.points.length >= 3
    ) {

        let cx = 0;
        let cy = 0;

        for (
            const point
            of polygon.points
        ) {

            cx += point.x;
            cy += point.y;

        }

        cx /=
            polygon.points.length;

        cy /=
            polygon.points.length;

        const text =
            zoneDefinition.label +
            " #" +
            String(
                polygonIndex + 1
            );

        ctx.font =
            "bold 20px Arial";

        ctx.lineWidth =
            4;

        ctx.strokeStyle =
            "black";

        ctx.fillStyle =
            zoneDefinition.stroke;

        ctx.strokeText(
            text,
            cx,
            cy
        );

        ctx.fillText(
            text,
            cx,
            cy
        );

    }

}


function redraw() {

    ctx.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    ctx.drawImage(
        image,
        0,
        0,
        canvas.width,
        canvas.height
    );

    for (
        const zoneDefinition
        of ZONES
    ) {

        roi[
            zoneDefinition.name
        ].forEach(
            (
                polygon,
                index
            ) => {

                drawPolygon(
                    zoneDefinition,
                    polygon,
                    index
                );

            }
        );

    }

    updateStatus();

}


function pointerToImageCoordinates(
    event
) {

    const rect =
        canvas.getBoundingClientRect();

    const scaleX =
        canvas.width /
        rect.width;

    const scaleY =
        canvas.height /
        rect.height;

    return {

        x:
            Math.round(
                (
                    event.clientX -
                    rect.left
                ) *
                scaleX
            ),

        y:
            Math.round(
                (
                    event.clientY -
                    rect.top
                ) *
                scaleY
            )

    };

}


function requiredZonesComplete() {

    const missing =
        [];

    for (
        const definition
        of ZONES
    ) {

        if (
            !definition.required
        ) {
            continue;
        }

        const completed =
            roi[
                definition.name
            ].some(
                polygon =>
                    polygon.closed &&
                    polygon.points.length >= 3
            );

        if (
            !completed
        ) {

            missing.push(
                definition.label
            );

        }

    }

    return missing;

}


function updateStatus() {

    const zoneName =
        currentZoneName();

    const polygon =
        currentPolygon();

    const definition =
        getZoneDefinition(
            zoneName
        );

    activeStatus.innerHTML =

        "<strong>Active:</strong> " +
        definition.label +

        " | polygon " +
        String(
            currentPolygonIndex() + 1
        ) +

        " | vertices = " +
        polygon.points.length +

        " | " +
        (
            polygon.closed
            ? "CLOSED"
            : "OPEN"
        );


    const missing =
        requiredZonesComplete();

    if (
        missing.length === 0
    ) {

        requiredStatus.innerHTML =
            '<span class="pass">' +
            "Required zone definitions complete." +
            "</span>";

    } else {

        requiredStatus.innerHTML =
            '<span class="warn">' +
            "Still required: " +
            missing.join(", ") +
            "</span>";

    }

}


function runQC() {

    const results =
        [];

    let hasError =
        false;


    for (
        const definition
        of ZONES
    ) {

        const polygons =
            roi[
                definition.name
            ];

        let validCount =
            0;


        polygons.forEach(
            (
                polygon,
                index
            ) => {

                /*
                Ignore untouched default empty polygon.
                */

                if (
                    polygon.points.length === 0
                ) {
                    return;
                }

                const prefix =
                    definition.label +
                    " #" +
                    String(
                        index + 1
                    );


                if (
                    !polygon.closed
                ) {

                    results.push({
                        level: "ERROR",
                        text:
                            prefix +
                            " is not closed."
                    });

                    hasError =
                        true;

                    return;
                }


                if (
                    polygon.points.length < 3
                ) {

                    results.push({
                        level: "ERROR",
                        text:
                            prefix +
                            " has fewer than 3 vertices."
                    });

                    hasError =
                        true;

                    return;
                }


                const area =
                    polygonArea(
                        polygon.points
                    );


                if (
                    area <= 1
                ) {

                    results.push({
                        level: "ERROR",
                        text:
                            prefix +
                            " has zero/invalid area."
                    });

                    hasError =
                        true;

                    return;
                }


                if (
                    polygonSelfIntersects(
                        polygon.points
                    )
                ) {

                    results.push({
                        level: "ERROR",
                        text:
                            prefix +
                            " self-intersects."
                    });

                    hasError =
                        true;

                    return;
                }


                const outOfBounds =
                    polygon.points.some(
                        point =>
                            point.x < 0 ||
                            point.x >= canvas.width ||
                            point.y < 0 ||
                            point.y >= canvas.height
                    );


                if (
                    outOfBounds
                ) {

                    results.push({
                        level: "ERROR",
                        text:
                            prefix +
                            " contains an out-of-image point."
                    });

                    hasError =
                        true;

                    return;
                }


                if (
                    (
                        definition.name ===
                        "intervention_zone"
                        ||
                        definition.name ===
                        "edge_circulation_zone"
                    )
                    &&
                    !polygonInsideAnalysis(
                        polygon
                    )
                ) {

                    results.push({
                        level: "ERROR",
                        text:
                            prefix +
                            " is not fully inside analysis_area."
                    });

                    hasError =
                        true;

                    return;
                }


                validCount +=
                    1;

                results.push({
                    level: "PASS",
                    text:
                        prefix +
                        " valid | area = " +
                        Math.round(
                            area
                        ) +
                        " px²."
                });

            }
        );


        if (
            definition.required &&
            validCount === 0
        ) {

            results.push({
                level: "ERROR",
                text:
                    definition.label +
                    " has no valid polygon."
            });

            hasError =
                true;

        }

    }


    /*
    Intervention-edge overlap is not a hard error,
    because zone priority resolves it.
    But it should be reviewed.
    */

    const intervention =
        roi[
            "intervention_zone"
        ].filter(
            polygon =>
                polygon.closed &&
                polygon.points.length >= 3
        );


    const circulation =
        roi[
            "edge_circulation_zone"
        ].filter(
            polygon =>
                polygon.closed &&
                polygon.points.length >= 3
        );


    for (
        let i = 0;
        i < intervention.length;
        i++
    ) {

        for (
            let j = 0;
            j < circulation.length;
            j++
        ) {

            if (
                polygonsOverlap(
                    intervention[i],
                    circulation[j]
                )
            ) {

                results.push({
                    level: "WARN",
                    text:
                        "Intervention #" +
                        String(i + 1) +
                        " overlaps Edge/Circulation #" +
                        String(j + 1) +
                        ". Intervention will have higher priority."
                });

            }

        }

    }


    let html =
        "<strong>GEOMETRY QC</strong><br><br>";


    for (
        const result
        of results
    ) {

        let className =
            "pass";

        if (
            result.level ===
            "WARN"
        ) {
            className =
                "warn";
        }

        if (
            result.level ===
            "ERROR"
        ) {
            className =
                "fail";
        }

        html +=
            '<div class="qc-row">' +
            '<span class="' +
            className +
            '">' +
            result.level +
            "</span>" +
            " | " +
            result.text +
            "</div>";

    }


    html +=
        "<br><strong>FINAL QC: " +
        (
            hasError
            ?
            '<span class="fail">FAIL</span>'
            :
            '<span class="pass">PASS</span>'
        ) +
        "</strong>";


    qcPanel.innerHTML =
        html;


    return {
        passed: !hasError,
        results: results
    };

}


function normalizedPoints(
    points
) {

    return points.map(
        point => [

            Number(
                (
                    point.x /
                    canvas.width
                ).toFixed(
                    8
                )
            ),

            Number(
                (
                    point.y /
                    canvas.height
                ).toFixed(
                    8
                )
            )

        ]
    );

}


function createOutputJSON(
    qcResult
) {

    const zones =
        {};


    for (
        const definition
        of ZONES
    ) {

        const validPolygons =
            roi[
                definition.name
            ].filter(
                polygon =>
                    polygon.points.length > 0
            );


        zones[
            definition.name
        ] = {

            required:
                definition.required,

            polygon_count:
                validPolygons.length,

            polygons:
                validPolygons.map(
                    (
                        polygon,
                        index
                    ) => ({

                        polygon_id:
                            (
                                definition.name +
                                "_" +
                                String(
                                    index + 1
                                ).padStart(
                                    2,
                                    "0"
                                )
                            ),

                        closed:
                            polygon.closed,

                        vertex_count:
                            polygon.points.length,

                        area_px2:
                            polygonArea(
                                polygon.points
                            ),

                        vertices_px:
                            polygon.points.map(
                                point => [
                                    point.x,
                                    point.y
                                ]
                            ),

                        vertices_normalized:
                            normalizedPoints(
                                polygon.points
                            )

                    })
                )

        };

    }


    return {

        schema_version:
            "2.0",

        school_id:
            META.school_id,

        location_id:
            META.location_id,

        condition:
            META.condition,

        camera_view_id:
            META.camera_view_id,

        reference_image:
            META.reference_image,

        reference_image_sha256:
            META.reference_image_sha256,

        image_width_px:
            canvas.width,

        image_height_px:
            canvas.height,

        coordinate_system:
            "image pixels; origin at top-left",

        position_definition:
            "foot point = (bbox center x, bbox bottom y2)",

        zone_priority: [
            "exclude_zone",
            "intervention_zone",
            "edge_circulation_zone",
            "other_analysis",
            "outside_analysis"
        ],

        zones:
            zones,

        geometry_qc: {
            passed:
                qcResult.passed,

            results:
                qcResult.results
        },

        interpretation: {

            analysis_area:
                "Union of all valid observable school floor-space polygons included in the study.",

            intervention_zone:
                "Area directly associated with the renovation or spatial design intervention.",

            edge_circulation_zone:
                "Peripheral circulation, access, transition, waiting, or edge-use area.",

            exclude_zone:
                "Visible but analytically invalid area such as parking, vehicles, fixed obstructions, or non-study space.",

            other_analysis:
                "Valid analysis space not classified as intervention or edge/circulation."

        }

    };

}


function downloadBlob(
    content,
    filename,
    mime
) {

    const blob =
        new Blob(
            [content],
            {
                type: mime
            }
        );

    const url =
        URL.createObjectURL(
            blob
        );

    const anchor =
        document.createElement(
            "a"
        );

    anchor.href =
        url;

    anchor.download =
        filename;

    document.body.appendChild(
        anchor
    );

    anchor.click();

    document.body.removeChild(
        anchor
    );

    URL.revokeObjectURL(
        url
    );

}


canvas.addEventListener(
    "click",
    event => {

        const polygon =
            currentPolygon();

        if (
            polygon.closed
        ) {

            alert(
                "Current polygon is closed. " +
                "Create a new polygon or reset this polygon."
            );

            return;

        }

        polygon.points.push(
            pointerToImageCoordinates(
                event
            )
        );

        redraw();

    }
);


document.getElementById(
    "newPolygonButton"
).addEventListener(
    "click",
    () => {

        const zoneName =
            currentZoneName();

        const existing =
            currentPolygon();

        if (
            existing.points.length > 0 &&
            !existing.closed
        ) {

            alert(
                "Close or reset the current polygon first."
            );

            return;

        }

        roi[
            zoneName
        ].push(
            {
                points: [],
                closed: false
            }
        );

        refreshPolygonSelect();

        polygonSelect.value =
            String(
                roi[
                    zoneName
                ].length - 1
            );

        redraw();

    }
);


document.getElementById(
    "closeButton"
).addEventListener(
    "click",
    () => {

        const polygon =
            currentPolygon();

        if (
            polygon.points.length < 3
        ) {

            alert(
                "Polygon requires at least 3 points."
            );

            return;

        }

        polygon.closed =
            true;

        refreshPolygonSelect();

        redraw();

    }
);


document.getElementById(
    "undoButton"
).addEventListener(
    "click",
    () => {

        const polygon =
            currentPolygon();

        if (
            polygon.closed
        ) {
            polygon.closed =
                false;
        }

        if (
            polygon.points.length > 0
        ) {
            polygon.points.pop();
        }

        refreshPolygonSelect();

        redraw();

    }
);


document.getElementById(
    "resetPolygonButton"
).addEventListener(
    "click",
    () => {

        const polygon =
            currentPolygon();

        polygon.points =
            [];

        polygon.closed =
            false;

        refreshPolygonSelect();

        redraw();

    }
);


document.getElementById(
    "deletePolygonButton"
).addEventListener(
    "click",
    () => {

        const zoneName =
            currentZoneName();

        const polygons =
            roi[
                zoneName
            ];

        if (
            polygons.length === 1
        ) {

            polygons[0] = {
                points: [],
                closed: false
            };

        } else {

            polygons.splice(
                currentPolygonIndex(),
                1
            );

        }

        refreshPolygonSelect();

        redraw();

    }
);


zoneSelect.addEventListener(
    "change",
    () => {

        refreshPolygonSelect();

        redraw();

    }
);


polygonSelect.addEventListener(
    "change",
    () => {

        redraw();

    }
);


document.getElementById(
    "validateButton"
).addEventListener(
    "click",
    () => {

        runQC();

    }
);


document.getElementById(
    "saveJsonButton"
).addEventListener(
    "click",
    () => {

        const qcResult =
            runQC();

        if (
            !qcResult.passed
        ) {

            alert(
                "ROI QC failed. Fix all ERROR items before saving."
            );

            return;

        }

        const output =
            createOutputJSON(
                qcResult
            );

        const filename =
            "roi_config_" +
            META.school_id +
            "_" +
            META.location_id +
            "_" +
            META.condition +
            ".json";


        downloadBlob(
            JSON.stringify(
                output,
                null,
                2
            ),
            filename,
            "application/json"
        );

    }
);


document.getElementById(
    "savePreviewButton"
).addEventListener(
    "click",
    () => {

        const qcResult =
            runQC();

        if (
            !qcResult.passed
        ) {

            alert(
                "ROI QC must PASS before exporting preview."
            );

            return;

        }

        canvas.toBlob(
            blob => {

                const url =
                    URL.createObjectURL(
                        blob
                    );

                const anchor =
                    document.createElement(
                        "a"
                    );

                anchor.href =
                    url;

                anchor.download =
                    "roi_preview_" +
                    META.school_id +
                    "_" +
                    META.location_id +
                    "_" +
                    META.condition +
                    ".png";

                document.body.appendChild(
                    anchor
                );

                anchor.click();

                document.body.removeChild(
                    anchor
                );

                URL.revokeObjectURL(
                    url
                );

            },
            "image/png"
        );

    }
);


function buildLegend() {

    const legend =
        document.getElementById(
            "legend"
        );

    for (
        const zone
        of ZONES
    ) {

        const item =
            document.createElement(
                "div"
            );

        item.className =
            "legend-item";


        const swatch =
            document.createElement(
                "div"
            );

        swatch.className =
            "swatch";

        swatch.style.background =
            zone.fill;

        swatch.style.borderColor =
            zone.stroke;


        const label =
            document.createElement(
                "span"
            );

        label.textContent =
            zone.label +
            (
                zone.required
                ? " [required]"
                : " [optional]"
            );


        item.appendChild(
            swatch
        );

        item.appendChild(
            label
        );

        legend.appendChild(
            item
        );

    }

}


for (
    const zone
    of ZONES
) {

    const option =
        document.createElement(
            "option"
        );

    option.value =
        zone.name;

    option.textContent =
        zone.label +
        (
            zone.required
            ? " [required]"
            : " [optional]"
        );

    zoneSelect.appendChild(
        option
    );

}


image.onload =
    () => {

        canvas.width =
            image.naturalWidth;

        canvas.height =
            image.naturalHeight;

        refreshPolygonSelect();

        redraw();

    };


image.onerror =
    () => {

        qcPanel.innerHTML =
            '<span class="fail">' +
            "ERROR: Reference image could not be loaded." +
            "</span>";

    };


updateMetadata();

buildLegend();

refreshPolygonSelect();

image.src =
    IMAGE_DATA_URI;

</script>

</body>
</html>
"""
    html = html.replace('__META_JSON__', metadata_json)
    html = html.replace('__IMAGE_DATA_URI__', image_data_uri)
    return html



def main() -> None:
    parser = argparse.ArgumentParser(description='Create a standalone multi-polygon browser ROI annotator with geometry quality control.')
    parser.add_argument('--image', required=True, help='Reference image path.')
    parser.add_argument('--school', required=True, help='School identifier, e.g. S01.')
    parser.add_argument('--location', required=True, help='Location identifier, e.g. L01_dome_1.')
    parser.add_argument('--condition', required=True, choices=['pre', 'post'], help='Reference condition.')
    parser.add_argument('--camera-view', default='default', help='Stable camera-view identifier.')
    args = parser.parse_args()
    project_root = project_root_from_script()
    image_path = Path(args.image).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f'Reference image not found:\n{image_path}')
    image_data_uri = image_to_data_uri(image_path)
    metadata = {
        'schema_version': SCHEMA_VERSION,
        'school_id': args.school,
        'location_id': args.location,
        'condition': args.condition,
        'camera_view_id': args.camera_view,
        'reference_image': str(image_path),
        'reference_image_sha256': file_sha256(image_path),
    }
    output_dir = project_root / 'outputs' / '01_roi_reference' / args.school / args.location / args.condition
    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = output_dir / 'roi_annotator_v2.html'
    html = build_html(image_data_uri=image_data_uri, metadata=metadata)
    html_path.write_text(html, encoding='utf-8')
    print()
    print('=' * 82)
    print('MULTI-POLYGON ROI ANNOTATOR CREATED')
    print('=' * 82)
    print(f'Schema       : {SCHEMA_VERSION}')
    print(f'School       : {args.school}')
    print(f'Location     : {args.location}')
    print(f'Condition    : {args.condition}')
    print(f'Camera view  : {args.camera_view}')
    print(f'Reference    : {image_path}')
    print()
    print(f'HTML         : {html_path}')
    print()
    print('Open roi_annotator_v2.html in Windows Chrome or Edge.')
    print()
    print('This version supports multiple disconnected polygons for each spatial zone.')
    print('Geometry QC must PASS before ROI JSON can be saved.')
    print('=' * 82)
if __name__ == '__main__':
    main()
