#pragma once
#include <cxxopts.hpp>
#include <stdexcept>
#include <string>
#include "compression_config.hpp"
#include <cmath>

class SemProxyOptions
{

 public:
  // Defaults
  int order = 2;
  int ex = 50, ey = 50, ez = 50;
  float lx = 2000.f, ly = 2000.f, lz = 2000.f;
  float srcx = 1010.f, srcy = 1010.f, srcz = 1010.f;
  float rcvx = 1410.f, rcvy = 1010.f, rcvz = 1010.f;
  //sismos: fichier d'entrée des récepteurs et CSV de sortie
  std::string rcv_file = "";
  std::string fft_file = "";
  std::string stats_file = "";
  // In-situ statistics mode: cpu | gpu | hostcopy
  std::string stats_mode = "cpu";
  std::string sismo_stats_file;
  int slice_interval = 0;
  std::string slice_plane = "XY";
  float slice_position = 1000.f;
  std::string slice_folder = "tp2/data/slices";
  // TP3 in-situ processing: one option per part ("none" = disabled)
  std::string insitu_viz = "none";       // part 1: in-situ visualization
  std::string insitu_compress = "none";  // part 2: compression
  std::string insitu_extra = "none";     // part 3: other processing
  std::string compress_file = "";  // CSV output of the compression ratios
  // Order in which the nodes are traversed before compression:
  // "natural" (mesh numbering) or "scan" (sorted by z, then y, then x)
  std::string compress_order = "natural";
    // 1: do not write the CSV snapshots when compression is enabled (the
  // compressed .cmp file replaces them); 0: write both
  int compress_no_csv = 0;
  // Steering: control file re-read every steer_interval steps
  std::string steer_file = "";
  int steer_interval = 10;
  // Driven outputs (--insitu-extra driven): snapshots are written when an
  // indicator says so, instead of every snap_time_interval steps.
  float driven_trigger = 0.f;   // event: write only while max|p| in the ROI >= this (0 = off)
  float driven_change = 0.f;    // adaptive: write when max|p - p_last| in the ROI >= this (0 = off)
  int driven_check = 1;         // evaluate the indicators every N steps
  float driven_stop = 0.f;      // early stop: max|p| in the ROI < this * peak (0 = off)
  int driven_patience = 5;      // ... during this many consecutive checks
  std::string driven_roi = "";  // region of interest "x0:x1,y0:y1,z0:z1" ("" = whole domain)
  std::string driven_file = ""; // CSV log of every decision
  std::string compress_bounds = "snapshot";  // snapshot | global
  float       compress_amax   = 0.f;         // borne fixe si bounds == global
  int stats_interval = 0;
  std::string sismo_file = "";
  std::string implem = "makutu";  // makutu|shiva
  std::string method = "sem";     // sem|dg
  std::string mesh = "cartesian";
  float dt = 0.001;
  float timemax = 1.5;
  bool autodt = false;
  // sponge boundaries parameters
  float boundaries_size = 0;
  bool surface_sponge = false;
  float taper_delta = 0.015;
  // Boolean to tell if the model is charged on nodes or on element
  bool isModelOnNodes = false;
  bool isElastic = false;
  bool is_snapshots = false;
  int snap_time_interval = 50;
  std::string snap_folder = "../data";
  std::string snap_format = "csv";  // csv | bin | both (legacy default preserved)
  std::string sismo_format = "csv";
  std::string metrics_file;
  std::string io_sync = "buffered";  // buffered | fsync
  bool record_receivers = true;
  bool quiet = false;
  bool step_probes = true;
  std::string visu_plane = "XY";
  float visu_position = 0.5f;
  int visu_width = 256;
  int visu_height = 256;
  std::string visu_format = "both";
  int visu_interval = 50;
  std::string visu_folder = "tp3/data/images";
  float visu_scale = 0.0f;
  bool visu_fsync = false;
  std::string visu_backend = "cpu";
  std::string visu_normalization = "local";
  int visu_window = 8;
  std::string insitu_maps = "none";
  std::string maps_folder = "tp3/data/maps";
  float maps_threshold = 0.01f;
  int maps_reference_interval = 0;
  bool maps_images = true;
  void validate() const
{
  if (order < 1)
    throw std::runtime_error("order must be >= 1");

  if (ex <= 0 || ey <= 0 || ez <= 0)
    throw std::runtime_error("ex/ey/ez must be > 0");

  if (lx <= 0 || ly <= 0 || lz <= 0)
    throw std::runtime_error("lx/ly/lz must be > 0");

  if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(timemax) || timemax <= 0)
    throw std::runtime_error("dt and timemax must be finite and > 0");
  for (const auto& format : {snap_format, sismo_format})
    if (format != "csv" && format != "bin" && format != "both")
      throw std::runtime_error("output format must be csv|bin|both");
  if (io_sync != "buffered" && io_sync != "fsync")
    throw std::runtime_error("io-sync must be buffered|fsync");
  if (!record_receivers && (!sismo_file.empty() || !fft_file.empty()))
    throw std::runtime_error("receiver outputs/statistics require --record-receivers=true");
  if (is_snapshots && snap_folder.empty())
    throw std::runtime_error("snap-folder must not be empty");

  if (is_snapshots && snap_time_interval <= 0)
    throw std::runtime_error("snap-time-interval must be > 0");
  if (stats_interval < 0 || slice_interval < 0)
    throw std::runtime_error("stats-interval and slice-interval must be >= 0");
  if (!record_receivers && !sismo_stats_file.empty())
    throw std::runtime_error("sismo-stats-file requires record-receivers");
  if (slice_plane != "XY" && slice_plane != "XZ" && slice_plane != "YZ")
    throw std::runtime_error("slice-plane must be XY|XZ|YZ");
  if (!std::isfinite(slice_position) || slice_position < 0 ||
      slice_position > (slice_plane == "XY" ? lz : slice_plane == "XZ" ? ly : lx))
    throw std::runtime_error("slice-position must be inside the domain");
  if (insitu_maps != "none" && insitu_maps != "all" && insitu_maps != "amplitude" &&
      insitu_maps != "arrival" && insitu_maps != "energy")
    throw std::runtime_error("insitu-maps must be none|amplitude|arrival|energy|all");
  if (!std::isfinite(maps_threshold) || maps_threshold <= 0 || maps_reference_interval < 0)
    throw std::runtime_error("maps-threshold must be positive and maps-reference-interval nonnegative");
  if (visu_backend != "cpu" && visu_backend != "gpu")
    throw std::runtime_error("visu-backend must be cpu|gpu");
  if (visu_normalization != "local" && visu_normalization != "fixed" && visu_normalization != "running")
    throw std::runtime_error("visu-normalization must be local|fixed|running");
  if (visu_window < 1 || (visu_normalization == "fixed" && visu_scale <= 0))
    throw std::runtime_error("Invalid normalization window or fixed scale");
  if (insitu_maps != "none" && maps_folder.empty())
    throw std::runtime_error("maps-folder must not be empty");

  CompressConfig cc;
  std::string err;

  if (!parse_compress(insitu_compress, cc, err))
    throw std::runtime_error(err);

  if (compress_bounds != "snapshot" && compress_bounds != "global")
    throw std::runtime_error("compress-bounds must be snapshot|global");

  if (compress_bounds == "global" && compress_amax <= 0.f)
    throw std::runtime_error("compress-amax must be > 0 with global bounds");

  if (cc.enabled && !is_snapshots)
    throw std::runtime_error("insitu-compress requires --is-snapshots");

  if (insitu_viz == "ppm" || (insitu_maps != "none" && maps_images))
  {
    if (mesh != "cartesian")
      throw std::runtime_error("PPM visualization requires cartesian mesh");

    if (visu_plane != "XY" &&
        visu_plane != "XZ" &&
        visu_plane != "YZ")
      throw std::runtime_error("Invalid visualization plane");

    if (!std::isfinite(visu_position) ||
        visu_position < 0.0f ||
        visu_position > 1.0f)
      throw std::runtime_error("Invalid slice position");

    if (visu_width < 2 || visu_height < 2)
      throw std::runtime_error("Invalid image dimensions");

    if (visu_interval <= 0)
      throw std::runtime_error("Invalid visualization interval");

    if (visu_format != "P3" &&
        visu_format != "P6" &&
        visu_format != "both")
      throw std::runtime_error("Invalid PPM format");

    if (!std::isfinite(visu_scale) || visu_scale < 0.0f)
      throw std::runtime_error("Invalid visualization scale");

    if (visu_folder.empty())
      throw std::runtime_error("Invalid visualization folder");
  }
}
  // Bind CLI flags to this instance (no --help here)
  static void bind_cli(cxxopts::Options& opts, SemProxyOptions& o)
  {
    opts.add_options()("o,order", "Order of approximation",
                       cxxopts::value<int>(o.order))(
        "ex", "Number of elements on X (Cartesian mesh)",
        cxxopts::value<int>(o.ex))("ey",
                                   "Number of elements on Y (Cartesian mesh)",
                                   cxxopts::value<int>(o.ey))(
        "ez", "Number of elements on Z (Cartesian mesh)",
        cxxopts::value<int>(o.ez))("lx", "Domain size X (Cartesian)",
                                   cxxopts::value<float>(o.lx))(
        "ly", "Domain size Y (Cartesian)", cxxopts::value<float>(o.ly))(
        "lz", "Domain size Z (Cartesian)", cxxopts::value<float>(o.lz))(
        "implem", "Implementation: makutu|shiva",
        cxxopts::value<std::string>(o.implem))(
        "method", "Method: sem|dg", cxxopts::value<std::string>(o.method))(
        "mesh", "Mesh: cartesian|ucartesian",
        cxxopts::value<std::string>(o.mesh))(
        "dt", "Time step selection in s (default = 0.001s)",
        cxxopts::value<float>(o.dt))(
        "timemax", "Duration of the simulation in s (default = 1.5s)",
        cxxopts::value<float>(o.timemax))(
        "auto-dt", "Select automatique dt via CFL equation.",
        cxxopts::value<bool>(o.autodt))(
        "boundaries-size", "Size of absorbing boundaries (meters)",
        cxxopts::value<float>(o.boundaries_size))(
        "sponge-surface", "Considere the surface's nodes as non sponge nodes",
        cxxopts::value<bool>(o.surface_sponge))(
        "taper-delta", "Taper delta for sponge boundaries value",
        cxxopts::value<float>(o.taper_delta))(
        "is-model-on-nodes",
        "Boolean to tell if the model is charged on nodes (true) or on element "
        "(false)",
        cxxopts::value<bool>(o.isModelOnNodes))(
        "is-elastic", "Elastic simulation", cxxopts::value<bool>(o.isElastic))(
        "rcv-file", "Input file with receiver positions (one x,y,z per line)",
        cxxopts::value<std::string>(o.rcv_file))(
        "sismo-file", "Output CSV file for the sismos (default sismos.csv)",
        cxxopts::value<std::string>(o.sismo_file))(
        "is-snapshots", "Save pressure snapshots",
        cxxopts::value<bool>(o.is_snapshots))(
        "snap-time-interval", "Number of time steps between two snapshots",
        cxxopts::value<int>(o.snap_time_interval))
        ("snap-folder", "Output folder for snapshots",
        cxxopts::value<std::string>(o.snap_folder))
        ("snap-format", "Snapshot format: csv | bin | both",
        cxxopts::value<std::string>(o.snap_format)->default_value("csv"))
        ("sismo-format", "Seismogram format: csv | bin | both",
        cxxopts::value<std::string>(o.sismo_format)->default_value("csv"))
        ("metrics-file", "Write structured execution metrics to JSON",
        cxxopts::value<std::string>(o.metrics_file))
        ("io-sync", "Output completion: buffered|fsync",
        cxxopts::value<std::string>(o.io_sync))
        ("record-receivers", "Sample receivers at every time step",
        cxxopts::value<bool>(o.record_receivers))
        ("quiet", "Disable pressure diagnostics in the time loop",
        cxxopts::value<bool>(o.quiet))
        ("step-probes",
        "Fence and time each stage of every step (false: one fence at the end, only run_s is measured)",
        cxxopts::value<bool>(o.step_probes))
        ("stats-interval",
        "Number of time steps between two in-situ statistics (0 = disabled)",
        cxxopts::value<int>(o.stats_interval))
        ("stats-file",
        "Output CSV file for the in-situ statistics",
        cxxopts::value<std::string>(o.stats_file))
        ("stats-mode",
        "In-situ stats mode: cpu|gpu|hostcopy (default cpu)",
        cxxopts::value<std::string>(o.stats_mode))
        ("sismo-stats-file", "Streaming receiver statistics CSV",
        cxxopts::value<std::string>(o.sismo_stats_file))
        ("slice-interval", "Time steps between binary slices (0 = disabled)",
        cxxopts::value<int>(o.slice_interval))
        ("slice-plane", "Slice plane: XY|XZ|YZ",
        cxxopts::value<std::string>(o.slice_plane))
        ("slice-position", "Requested slice coordinate in meters (nearest nodal plane)",
        cxxopts::value<float>(o.slice_position))
        ("slice-folder", "Binary slice output folder",
        cxxopts::value<std::string>(o.slice_folder))
        ("fft-file",
        "Output CSV file for the in-situ cuFFT spectra",
        cxxopts::value<std::string>(o.fft_file))
        ("insitu-viz", "In-situ visualization mode (none = disabled)",
        cxxopts::value<std::string>(o.insitu_viz))(
        "insitu-compress", "In-situ compression mode (none = disabled)",
        cxxopts::value<std::string>(o.insitu_compress))(
        "insitu-extra", "Other in-situ processing (none = disabled)",
        cxxopts::value<std::string>(o.insitu_extra))
        ("compress-bounds", "Quantization bounds: snapshot|global",
          cxxopts::value<std::string>(o.compress_bounds))
        ("compress-amax", "Fixed max |p| used when compress-bounds=global",
          cxxopts::value<float>(o.compress_amax))
        ("compress-file", "Output CSV file for the in-situ compression ratios",
          cxxopts::value<std::string>(o.compress_file))
        ("compress-order", "Node traversal order before compression: natural|scan",
          cxxopts::value<std::string>(o.compress_order)->default_value("natural"))
        ("compress-no-csv", "1: replace the CSV snapshots by the compressed ones",
          cxxopts::value<int>(o.compress_no_csv)->default_value("0"))        
("steer-file", "Steering control file, re-read during the run",
          cxxopts::value<std::string>(o.steer_file))
        ("steer-interval", "Read the steering file every N time steps",
          cxxopts::value<int>(o.steer_interval)->default_value("10"))
        ("driven-trigger", "Driven outputs: write only while max|p| in the ROI >= value (0 = off)",
          cxxopts::value<float>(o.driven_trigger))
        ("driven-change", "Driven outputs: write when max|p - p_last| in the ROI >= value (0 = off)",
          cxxopts::value<float>(o.driven_change))
        ("driven-check", "Driven outputs: evaluate the indicators every N steps",
          cxxopts::value<int>(o.driven_check))
        ("driven-stop", "Driven outputs: stop when max|p| in the ROI < value * peak (0 = off)",
          cxxopts::value<float>(o.driven_stop))
        ("driven-patience", "Driven outputs: consecutive checks below the stop threshold",
          cxxopts::value<int>(o.driven_patience))
        ("driven-roi", "Driven outputs: region of interest x0:x1,y0:y1,z0:z1",
          cxxopts::value<std::string>(o.driven_roi))
        ("driven-file", "Driven outputs: CSV log of the decisions",
          cxxopts::value<std::string>(o.driven_file));

    opts.add_options()
    ("visu-plane", "Slice plane: XY, XZ or YZ",
        cxxopts::value<std::string>(o.visu_plane))
    ("visu-position", "Relative slice position",
        cxxopts::value<float>(o.visu_position))
    ("visu-width", "Image width",
        cxxopts::value<int>(o.visu_width))
    ("visu-height", "Image height",
        cxxopts::value<int>(o.visu_height))
    ("visu-format", "PPM format: P3, P6 or both",
        cxxopts::value<std::string>(o.visu_format))
    ("visu-interval", "Visualization interval",
        cxxopts::value<int>(o.visu_interval))
    ("visu-folder", "Output directory",
        cxxopts::value<std::string>(o.visu_folder))
    ("visu-scale", "Fixed symmetric pressure scale (0 = automatic)",
        cxxopts::value<float>(o.visu_scale))
    ("visu-fsync", "Force fsync on each PPM output",
        cxxopts::value<bool>(o.visu_fsync))
    ("visu-backend", "Image computation: cpu|gpu", cxxopts::value<std::string>(o.visu_backend))
    ("visu-normalization", "Pressure normalization: local|fixed|running", cxxopts::value<std::string>(o.visu_normalization))
    ("visu-window", "Number of images in the running maximum window", cxxopts::value<int>(o.visu_window))
    ("insitu-maps", "Accumulated maps: none|amplitude|arrival|energy|all", cxxopts::value<std::string>(o.insitu_maps))
    ("maps-folder", "Map output folder", cxxopts::value<std::string>(o.maps_folder))
    ("maps-threshold", "Absolute pressure threshold for first arrival", cxxopts::value<float>(o.maps_threshold))
    ("maps-reference-interval", "Snapshot sampling interval for map comparison (0 disables)", cxxopts::value<int>(o.maps_reference_interval))
    ("maps-images", "Write final map slices as P6 images", cxxopts::value<bool>(o.maps_images));
    }
};
