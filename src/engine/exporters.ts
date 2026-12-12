import { BoulderRecord, HazardCell, LunarSiteConfig, RoverRouteResult } from '../types/lunar';
import { formatHazardClassLabel } from './hazardEngine';
import { GRID_DIM } from './lunarTerrain';

function triggerBrowserDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function exportGeoJsonAnalysis(
  site: LunarSiteConfig,
  boulders: BoulderRecord[],
  cells: HazardCell[],
  route: RoverRouteResult | null,
  roverThresholdM: number
): void {
  const features: Record<string, unknown>[] = [];

  for (const b of boulders.filter((item) => item.isDetectedInSource)) {
    features.push({
      type: 'Feature',
      geometry: {
        type: 'Point',
        coordinates: [b.lon, b.lat],
      },
      properties: {
        featureType: 'candidate_boulder',
        id: b.id,
        site: site.id,
        diameter_m: b.diameterM,
        height_m: b.heightM,
        shadow_length_m: b.shadowLengthM,
        uncertainty_m: b.uncertaintyM,
        confidence: b.confidence,
        hazard_class: formatHazardClassLabel(b.hazardClass),
        provenance: 'LUNARIS_ANALYSIS',
      },
    });
  }

  for (const c of cells) {
    features.push({
      type: 'Feature',
      geometry: {
        type: 'Point',
        coordinates: [Number(c.lon.toFixed(6)), Number(c.lat.toFixed(6))],
      },
      properties: {
        featureType: 'hazard_cell_centroid',
        cell_id: c.cellId,
        row: c.row,
        col: c.col,
        hazard_class: formatHazardClassLabel(c.hazardClass),
        max_boulder_diameter_m: c.maxObservedDiameterM,
        max_crater_diameter_m: c.maxCraterDiameterM,
        slope_deg: c.slopeDeg,
        p_seen: c.pSeen,
        p_hidden: c.pHidden,
        p_combined: c.pCombined,
        upper_bound_height_m: c.upperBoundHeightM,
        rover_threshold_m: roverThresholdM,
      },
    });
  }

  if (route && route.reachable && route.waypoints.length > 1) {
    features.push({
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: route.waypoints.map((wp) => {
          const cell = cells.find((c) => c.row === wp.row && c.col === wp.col);
          return [
            Number((cell?.lon ?? site.centerLon).toFixed(6)),
            Number((cell?.lat ?? site.centerLat).toFixed(6)),
          ];
        }),
      },
      properties: {
        featureType: 'simulated_rover_route',
        label: route.label,
        distance_m: route.distanceM,
        accumulated_hazard_cost: route.accumulatedHazardCost,
        relative_risk: route.relativeRiskLabel,
        disclaimer: 'Demonstrative D* Lite route over simulated hazard grid; not flight certified.',
      },
    });
  }

  const geojson = {
    type: 'FeatureCollection',
    name: `lunar_intelligence_${site.id}`,
    metadata: {
      platform: 'LUNARIS — Chandrayaan-3 Terrain Intelligence Platform',
      site: site.name,
      criteria: {
        safe: 'boulder < 20 cm, crater < 0.6 m, slope < 5°',
        warning: 'boulder 20-25 cm, crater 0.6-1.2 m, slope 5-10°',
        dangerous: 'boulder > 25 cm, crater > 1.2 m, slope > 10°',
      },
      roverThresholdM,
      generatedAt: new Date().toISOString(),
    },
    features,
  };

  const blob = new Blob([JSON.stringify(geojson, null, 2)], {
    type: 'application/geo+json',
  });
  triggerBrowserDownload(blob, `lunar-intelligence-${site.id}.geojson`);
}

export function exportBoulderCsv(
  site: LunarSiteConfig,
  boulders: BoulderRecord[],
  cells: HazardCell[]
): void {
  const header = [
    'record_type',
    'id',
    'site_id',
    'lat_deg',
    'lon_deg',
    'local_x_m',
    'local_z_m',
    'boulder_diameter_m',
    'crater_diameter_m',
    'slope_deg',
    'height_m',
    'shadow_length_m',
    'uncertainty_m',
    'p_seen',
    'p_hidden',
    'p_combined',
    'chandrayaan3_status',
  ].join(',');

  const boulderRows = boulders
    .filter((b) => b.isDetectedInSource)
    .map((b) =>
      [
        'BOULDER',
        b.id,
        site.id,
        b.lat.toFixed(6),
        b.lon.toFixed(6),
        b.x.toFixed(2),
        b.z.toFixed(2),
        b.diameterM.toFixed(2),
        'N/A',
        'N/A',
        b.heightM.toFixed(2),
        b.shadowLengthM.toFixed(2),
        b.uncertaintyM.toFixed(2),
        b.pSeenHazard.toFixed(3),
        'N/A',
        b.pSeenHazard.toFixed(3),
        formatHazardClassLabel(b.hazardClass),
      ].join(',')
    );

  const cellRows = cells.map((c) =>
    [
      'CELL',
      c.cellId,
      site.id,
      c.lat.toFixed(6),
      c.lon.toFixed(6),
      c.centerX.toFixed(2),
      c.centerZ.toFixed(2),
      c.maxObservedDiameterM.toFixed(2),
      c.maxCraterDiameterM.toFixed(2),
      c.slopeDeg.toFixed(1),
      c.upperBoundHeightM.toFixed(2),
      'N/A',
      c.uncertaintyM.toFixed(2),
      c.pSeen.toFixed(3),
      c.pHidden.toFixed(3),
      c.pCombined.toFixed(3),
      formatHazardClassLabel(c.hazardClass),
    ].join(',')
  );

  const csvContent = [header, ...boulderRows, ...cellRows].join('\n');
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  triggerBrowserDownload(blob, `lunar-intelligence-${site.id}-catalogue.csv`);
}

/**
 * Generates a valid uncompressed baseline 8-bit grayscale GeoTIFF (.tif)
 * encoding the 24x24 combined hazard probability raster (0..254, 255 = NO_DATA)
 * with GeoTIFF ModelPixelScaleTag (33550) and ModelTiepointTag (33922).
 */
export function exportHazardGeoTiff(site: LunarSiteConfig, cells: HazardCell[]): void {
  const width = GRID_DIM;
  const height = GRID_DIM;
  const pixelCount = width * height; // 576 bytes

  const ifdEntryCount = 11;
  const headerSize = 8;
  const ifdOffset = headerSize;
  const ifdSize = 2 + ifdEntryCount * 12 + 4; // 138 bytes
  const extraDataOffset = ifdOffset + ifdSize; // 146

  // Extra data:
  // - ModelPixelScaleTag: 3 doubles = 24 bytes (offset 146)
  // - ModelTiepointTag: 6 doubles = 48 bytes (offset 170)
  // - Pixel strip data: 576 bytes (offset 218)
  const scaleTagOffset = extraDataOffset;
  const tiepointTagOffset = scaleTagOffset + 24;
  const stripOffset = tiepointTagOffset + 48;
  const totalSize = stripOffset + pixelCount;

  const buffer = new ArrayBuffer(totalSize);
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  // TIFF Header (Little-endian 'II', magic 42, IFD0 offset)
  bytes[0] = 0x49; // 'I'
  bytes[1] = 0x49; // 'I'
  view.setUint16(2, 42, true);
  view.setUint32(4, ifdOffset, true);

  let cursor = ifdOffset;
  view.setUint16(cursor, ifdEntryCount, true);
  cursor += 2;

  const writeTag = (tag: number, type: number, count: number, valueOrOffset: number) => {
    view.setUint16(cursor, tag, true);
    view.setUint16(cursor + 2, type, true);
    view.setUint32(cursor + 4, count, true);
    view.setUint32(cursor + 8, valueOrOffset, true);
    cursor += 12;
  };

  // Standard TIFF 6.0 Baseline Grayscale tags (ascending tag order required by TIFF spec)
  writeTag(256, 4, 1, width); // ImageWidth
  writeTag(257, 4, 1, height); // ImageLength
  writeTag(258, 3, 1, 8); // BitsPerSample = 8
  writeTag(259, 3, 1, 1); // Compression = 1 (None)
  writeTag(262, 3, 1, 1); // PhotometricInterpretation = 1 (BlackIsZero)
  writeTag(273, 4, 1, stripOffset); // StripOffsets
  writeTag(277, 3, 1, 1); // SamplesPerPixel = 1
  writeTag(278, 4, 1, height); // RowsPerStrip
  writeTag(279, 4, 1, pixelCount); // StripByteCounts
  // GeoTIFF tags (IEEE Double = type 12)
  writeTag(33550, 12, 3, scaleTagOffset); // ModelPixelScaleTag
  writeTag(33922, 12, 6, tiepointTagOffset); // ModelTiepointTag

  // Next IFD offset = 0
  view.setUint32(cursor, 0, true);

  // Write ModelPixelScaleTag (5m in lunar degrees approx)
  const degPerCell = 5 / 30323;
  view.setFloat64(scaleTagOffset, degPerCell, true);
  view.setFloat64(scaleTagOffset + 8, degPerCell, true);
  view.setFloat64(scaleTagOffset + 16, 0, true);

  // Write ModelTiepointTag (0,0,0 -> top-left lon,lat,0)
  view.setFloat64(tiepointTagOffset, 0, true);
  view.setFloat64(tiepointTagOffset + 8, 0, true);
  view.setFloat64(tiepointTagOffset + 16, 0, true);
  view.setFloat64(tiepointTagOffset + 24, site.centerLon - 60 / 30323, true);
  view.setFloat64(tiepointTagOffset + 32, site.centerLat + 60 / 30323, true);
  view.setFloat64(tiepointTagOffset + 40, 0, true);

  // Write 24x24 hazard probability raster (0..254 = risk, 255 = NO_DATA)
  for (const cell of cells) {
    const idx = cell.row * GRID_DIM + cell.col;
    if (!cell.hasData) {
      bytes[stripOffset + idx] = 255;
    } else {
      bytes[stripOffset + idx] = Math.min(254, Math.max(0, Math.round(cell.pCombined * 254)));
    }
  }

  const blob = new Blob([buffer], { type: 'image/tiff' });
  triggerBrowserDownload(blob, `lunar-intelligence-${site.id}-hazard-raster.tif`);
}
