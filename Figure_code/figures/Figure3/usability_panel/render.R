#!/usr/bin/env Rscript
# Fig. 3b (Usability), manuscript layout matched to the measured Fig. 3 panel
# (1429x1010 full figure; right panel origin (793,10), crop ~633x978, AR 0.647).
# Output page 8.41 x 13 in  ==  633 x 978 reference px at 75.25 px/in.
# Data: usability_S8_1216.csv (verified 28x5 values and order, unchanged).
# Style: regular-weight method names, black-outlined rank bars on the 0-10
# #fff7bc->#d95f0e domain, circular bubbles (Size=(score-min+1)^2 mapping),
# slanted italic column headings, right-side "Score" legend (regular weight),
# header colors unchanged (#787878 / #C96220 / #EEEEEE).
args <- commandArgs(trailingOnly=TRUE)
ROOT <- normalizePath(if (length(args)) args[[1L]] else ".", mustWork=TRUE)
OUT <- if (length(args) >= 2L) args[[2L]] else file.path(ROOT, "output")
OUT <- normalizePath(OUT, winslash="/", mustWork=FALSE)
for (d in c("figures","tables","logs")) dir.create(file.path(OUT,d),recursive=TRUE,showWarnings=FALSE)
read_csv <- function(path) read.csv(path,check.names=FALSE,stringsAsFactors=FALSE,
  na.strings=c("NA","NaN",""),fileEncoding="UTF-8-BOM")

# ---- data (identical to the verified Fig3b_usability_S8_1216_v4 run) ----
new <- read_csv(file.path(ROOT,"inputs","usability_S8_1216.csv"))
category_order <- c("Installability","Code quality","Usage guidance",
  "Maintenance","Publication quality")
cat_labels <- c("Installability","Code quality","Usage guidance",
  "Maintenance","Publication")
stopifnot(nrow(new)==28L, !anyDuplicated(new$Method),
  setequal(names(new), c("Method","Weighted usability",category_order)))
pal <- read_csv(file.path(ROOT,"inputs","method_colors.csv"))
pal <- pal[order(pal$method_order), ]
fixed_order <- match(new$Method, pal$method)
u <- new[order(-new[["Weighted usability"]], fixed_order), ]
u$rank <- rank(-u[["Weighted usability"]], ties.method="average")
u_order <- u$Method
N <- nrow(u)
min_score <- min(unlist(u[category_order]), na.rm=TRUE)
max_score <- max(unlist(u[category_order]), na.rm=TRUE)

# ---- measured manuscript geometry (reference px -> inches, 75.25 px/in) ----
S <- 75.25; H <- 13.0; W <- 8.41
inx <- function(px) px/S                      # horizontal, panel-local
iny <- function(py) H - py/S                  # vertical: px from panel top -> in from bottom
# 1) header band
METHOD_X0 <- inx(0);   METHOD_X1 <- inx(135)   # Methods box x 793-928
METHOD_YT <- iny(1);   METHOD_YB <- iny(71)    # Methods box y 11-81
ORANGE_X1 <- inx(560)                          # orange x 928-1353 (stops before legend)
ORANGE_YT <- iny(1);   ORANGE_YB <- iny(40)    # orange y 11-50
RANK_X0 <- inx(135);   RANK_X1 <- inx(260)     # Rank box x 928-1053
RANK_YT <- iny(40);    RANK_YB <- iny(71)      # Rank box y 50-81 (same base as Methods)
# 2) method names / rank bars
LABEL_X <- inx(2)                              # names left edge x=795
ROW_Y1 <- iny(134); ROW_YN <- iny(960)         # first/last row centers y=144/970
row_pitch <- (ROW_Y1-ROW_YN)/(N-1)
row_y <- ROW_Y1 - (seq_len(N)-1)*row_pitch
BAR_X0 <- inx(144)                             # bars left edge x=937
BAR_FULL <- (inx(259)-BAR_X0)/ (9.12175/10)    # first bar right end x=1052 at U=9.12175
BAR_H <- .85*row_pitch
# 3) bubble columns (centers x=1097/1152/1207/1263/1318)
col_x <- inx(c(304,359,414,470,525))
# 4) legend anchors: Score title (1362,641), dots x=1374, y=660..777
LEG_TITLE_X <- inx(569); LEG_TITLE_Y <- iny(631)
LEG_DOT_X <- inx(581)
LEG_DOT_Y1 <- iny(650); LEG_DOT_YN <- iny(767)
LEG_DOT_Y <- LEG_DOT_Y1 - (seq_len(6)-1)*(LEG_DOT_Y1-LEG_DOT_YN)/5
LEG_LABEL_X <- inx(581)+.14
# bubble size calibration: ggplot-equivalent, diameter linear in score
# (Size=(score-min+1)^2 through the sqrt-based size scale)
bubble_range <- c(3.34, 9.54)                  # aesthetic size; diameter_mm = .7075*size
size_of <- function(s) bubble_range[[1]] +
  (s-min_score)/(max_score-min_score)*(bubble_range[[2]]-bubble_range[[1]])
dot_diam_in <- function(s) .7075*size_of(s)/25.4
u_bar_colors <- circlize::colorRamp2(c(0,10), c("#fff7bc","#d95f0e"))
font_family <- "sans"
methods_gray <- "#787878"; header_orange <- "#C96220"; rank_lightgray <- "#EEEEEE"
text_in <- function(label,x,y,size=10,bold=FALSE,just="centre",rot=0,col="black",italic=FALSE) {
  grid::grid.text(label,x=grid::unit(x,"in"),y=grid::unit(y,"in"),just=just,rot=rot,
    gp=grid::gpar(fontfamily=font_family,fontsize=size,
      fontface=if (bold) "bold" else if (italic) "italic" else "plain",col=col))
}

# ---- bubble panel: continuous scales, zero expansion, exact centers ----
long <- do.call(rbind, lapply(seq_len(N), function(i) data.frame(
  method=u_order[[i]], row=as.integer(i), category=category_order,
  score=unlist(u[i, category_order]), stringsAsFactors=FALSE)))
long$Size <- (long$score - min_score + 1)^2
long$cx <- as.integer(factor(long$category, levels=category_order))
long$cy <- N+1-long$row
bp <- ggplot2::ggplot(long, ggplot2::aes(x=cx, y=cy, size=Size, fill=score)) +
  ggplot2::geom_point(shape=21, color="black") +
  ggplot2::scale_x_continuous(limits=c(0,6), expand=ggplot2::expansion(0)) +
  ggplot2::scale_y_continuous(limits=c(0,29), expand=ggplot2::expansion(0)) +
  ggplot2::scale_fill_gradient(low="#fff7bc", high="#d95f0e",
    limits=c(min_score,max_score), name="Score") +
  ggplot2::scale_size_continuous(range=bubble_range, limits=range(long$Size),
    breaks=(4:9-min_score+1)^2, labels=4:9, name="Score") +
  ggplot2::theme_void(base_family=font_family) +
  ggplot2::theme(plot.margin=ggplot2::margin(0,0,0,0))
bp_gt <- ggplot2::ggplotGrob(bp)
bubble_panel <- bp_gt$grobs[[which(bp_gt$layout$name=="panel")]]
bl <- ggplot2::ggplot_build(bp)$data[[1]]
stopifnot(nrow(bl)==N*5L, all(bl$shape==21))
# panel placement so value j -> col_x[[j]] and row i -> row_y[[i]]
d_col <- (col_x[[5]]-col_x[[1]])/4
BUB_X0 <- col_x[[1]] - d_col; BUB_W <- 6*d_col      # value j at fraction j/6
Hp <- 29*row_pitch                                   # value v at fraction v/29
# row i (value N+1-i) center at fraction (N+1-i)/29 of panel height:
#   row_y[[N]] = BUB_YB + Hp*(1/29)  ->  BUB_YB = row_y[[N]] - Hp/29
BUB_YB <- row_y[[N]] - Hp/29
stopifnot(abs((BUB_YB + Hp*28/29) - row_y[[1]]) < 1e-9)

draw_panel <- function() {
  # header band
  grid::grid.rect(x=grid::unit(METHOD_X0,"in"),y=grid::unit(METHOD_YB,"in"),
    width=grid::unit(METHOD_X1-METHOD_X0,"in"),height=grid::unit(METHOD_YT-METHOD_YB,"in"),
    just=c("left","bottom"),gp=grid::gpar(fill=methods_gray,col=NA))
  text_in("Methods",(METHOD_X0+METHOD_X1)/2,(METHOD_YT+METHOD_YB)/2,size=13,bold=TRUE,col="white")
  grid::grid.rect(x=grid::unit(METHOD_X1,"in"),y=grid::unit(ORANGE_YB,"in"),
    width=grid::unit(ORANGE_X1-METHOD_X1,"in"),height=grid::unit(ORANGE_YT-ORANGE_YB,"in"),
    just=c("left","bottom"),gp=grid::gpar(fill=header_orange,col=NA))
  text_in("b. Usability",(METHOD_X1+ORANGE_X1)/2,(ORANGE_YT+ORANGE_YB)/2,size=13,bold=TRUE,col="white")
  grid::grid.rect(x=grid::unit(RANK_X0,"in"),y=grid::unit(RANK_YB,"in"),
    width=grid::unit(RANK_X1-RANK_X0,"in"),height=grid::unit(RANK_YT-RANK_YB,"in"),
    just=c("left","bottom"),gp=grid::gpar(fill=rank_lightgray,col=NA))
  text_in("Rank",(RANK_X0+RANK_X1)/2,(RANK_YT+RANK_YB)/2,size=11)
  # slanted italic column headings above their columns (clear of the Rank box)
  for (j in seq_len(5))
    text_in(cat_labels[[j]], col_x[[j]]+.28, ORANGE_YB-.05,
      size=9.5, italic=TRUE, just="right", rot=30)
  # method names: regular weight
  for (i in seq_len(N)) text_in(u_order[[i]], LABEL_X, row_y[[i]], size=12, just="left")
  # rank bars
  for (i in seq_len(N)) {
    v <- u[["Weighted usability"]][[i]]
    grid::grid.rect(x=grid::unit(BAR_X0,"in"),y=grid::unit(row_y[[i]],"in"),
      width=grid::unit(BAR_FULL*v/10,"in"),height=grid::unit(BAR_H,"in"),
      just=c("left","centre"),gp=grid::gpar(fill=u_bar_colors(v),col="black",lwd=1))
  }
  # bubble panel
  grid::pushViewport(grid::viewport(x=grid::unit(BUB_X0,"in"),y=grid::unit(BUB_YB,"in"),
    width=grid::unit(BUB_W,"in"),height=grid::unit(Hp,"in"),
    just=c("left","bottom"),clip="off"))
  grid::grid.draw(bubble_panel); grid::popViewport()
  # legend: regular-weight title, six filled circles 4-9, measured anchors
  text_in("Score", LEG_TITLE_X, LEG_TITLE_Y, size=11, just="left")
  scores_l <- 4:9
  for (k in seq_len(6)) {
    s <- scores_l[[k]]
    grid::grid.circle(x=grid::unit(LEG_DOT_X,"in"),y=grid::unit(LEG_DOT_Y[[k]],"in"),
      r=grid::unit(dot_diam_in(s)/2,"in"),
      gp=grid::gpar(fill=u_bar_colors(s),col="black",lwd=1))
    text_in(as.character(s), LEG_LABEL_X, LEG_DOT_Y[[k]], size=10, just="left")
  }
}

# ---- export: vector PDF and SVG, 600-dpi PNG ----
stem <- file.path(OUT,"figures","Fig3b_usability_S8_1216_v4_final")
grDevices::cairo_pdf(paste0(stem,".pdf"),width=W,height=H,family=font_family)
grid::grid.newpage(); draw_panel(); grDevices::dev.off()
svglite::svglite(paste0(stem,".svg"),width=W,height=H,system_fonts=list(sans=font_family))
grid::grid.newpage(); draw_panel(); grDevices::dev.off()
grDevices::png(paste0(stem,".png"),width=W,height=H,units="in",res=600,type="cairo",family=font_family)
grid::grid.newpage(); draw_panel(); grDevices::dev.off()

# ---- plotting CSV and checks ----
write.csv(u[, c("Method","Weighted usability",category_order,"rank")],
  file.path(OUT,"figures","Fig3b_usability_S8_1216_v4_final_plotting.csv"),
  row.names=FALSE, na="")
write.csv(data.frame(plot_row=seq_len(nrow(bl)), method=long$method, row=long$row,
    category=long$category, display_label=cat_labels[long$cx], score=long$score,
    Size=long$Size, size_aesthetic=size_of(long$score),
    diameter_mm=.7075*size_of(long$score), shape=21, stroke="black",
    center_x_in=BUB_X0+BUB_W*long$cx/6, center_y_in=BUB_YB+Hp*long$cy/29),
  file.path(OUT,"tables","usability_bubble_layer_manuscript.csv"), row.names=FALSE, na="")
writeLines(capture.output(sessionInfo()), file.path(OUT,"logs","R_sessionInfo.txt"))
writeLines(c(
  "Geometry matched to measured manuscript Fig. 3 right panel (origin 793,10; 633x978 px).",
  "Scale: 75.25 px/in; page 8.41 x 13 in.",
  "Methods box 0-135 x 1-71 px; orange band 135-560 x 1-40 px; Rank box 135-260 x 40-81 px.",
  "Method names regular weight at x=2 px, rows y=134..960 px.",
  "Rank bars from x=144 px; first bar right end x=259 px at U=9.12175 (domain 0-10).",
  "Bubble column centers at panel-local x=304/359/414/470/525 px; row centers = name rows.",
  "Legend: 'Score' regular weight at (569,631) px; dots x=581 px, y=650..767 px, scores 4-9.",
  "Bubble diameters: ggplot-equivalent linear-in-score mapping, 2.36 mm (4) to 6.75 mm (9).",
  "Header colors unchanged: #787878 / #C96220 / #EEEEEE; fills #fff7bc->#d95f0e.",
  "Data and order: usability_S8_1216.csv, unchanged from the verified v4 run."
), file.path(OUT,"logs","plot_changes_and_assumptions.txt"))
cat("order:", paste(u_order, collapse="; "), "\n")
cat("bubbles:", nrow(bl), " rows:", N, "\nDone:", OUT, "\n")
