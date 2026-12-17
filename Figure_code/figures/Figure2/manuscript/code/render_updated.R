#!/usr/bin/env Rscript
# Reuse original scientific plot functions, fixed baseline axes, and one new column.
cmd <- commandArgs(trailingOnly=TRUE)
RUN <- normalizePath(cmd[[1]],mustWork=TRUE)
SOURCE <- normalizePath(cmd[[2]],mustWork=TRUE)
VIEW <- cmd[[3]]
stopifnot(VIEW %in% c("Combined","Real","Simulation"))
FINAL_OUT <- file.path(SOURCE,"figures")
dir.create(FINAL_OUT,recursive=TRUE,showWarnings=FALSE)
BASELINE <- read.csv(file.path(SOURCE,"inputs/baseline/plotting_all_views.csv"),check.names=FALSE)
OVERRIDE <- jsonlite::fromJSON(file.path(SOURCE,"inputs/authorized_overrides.json"))
CORRELATION <- read.csv(file.path(SOURCE,"tables/correlation_display_values.csv"),
  stringsAsFactors=FALSE,check.names=FALSE,colClasses=c(label="character"))
COR_W <- 1.16; COR_STEP <- 1.24

limit_for <- function(metric,view) {
  q<-BASELINE[BASELINE$baseline_view==view & !is.na(BASELINE$metric) &
    BASELINE$metric==metric & is.finite(BASELINE$scale_min),]
  stopifnot(nrow(q)>0)
  rr<-c(min(q$scale_min),max(q$scale_max))
  if(view=="Real" && metric=="CBDir") rr[[1]]<-OVERRIDE$Real_CBDir_lower
  rr
}
original_main <- readLines(file.path(SOURCE,"code/original/plot_main_figures.R"),warn=FALSE)
fixed_main <- original_main
target<-"scale_x_discrete(limits=rev(order),drop=FALSE)+coord_flip()+"
replacement<-paste0("scale_x_discrete(limits=rev(order),drop=FALSE)+",
  "scale_y_continuous(limits=limit_for(metric,view),expand=expansion(mult=0))+coord_flip()+")
stopifnot(sum(grepl(target,fixed_main,fixed=TRUE))==1L)
fixed_main<-gsub(target,replacement,fixed_main,fixed=TRUE)
BASE<-file.path(RUN,"reference/baseline26")

correlation_rows <- function(view,include_pair=FALSE) {
  q<-CORRELATION[CORRELATION$view==view,]
  chosen<-c(order,if(include_pair) pair_order else character(0))
  q<-q[match(chosen,q$method),];stopifnot(identical(q$method,chosen))
  q$label[is.na(q$label)]<-"NA"
  q$value<-q$mean_pairwise_rescaled_cosine
  q$metric<-"Batch-run mean pairwise rescaled cosine"
  q$plot_role<-"batch_run_correlation"
  q$source_view<-view;q$display_context<-view
  q$reference_group<-c(rep("original26",length(order)),
    if(include_pair) rep("paired2_real",length(pair_order)) else character(0))
  q$local_row<-c(seq_along(order),if(include_pair) seq_along(pair_order) else integer(0))
  q$plot_row<-q$local_row
  q$y_inches<-c(
    if(include_pair) row_positions(26,H_BASE) else row_positions(),
    if(include_pair) row_positions(2,H_PAIR) else numeric(0))
  q$PDF_x_center_points<-(C_COR_X+COR_W/2)*72
  q$PDF_y_center_points<-(H-q$y_inches)*72
  q$panel_left_inches<-C_COR_X;q$panel_width_inches<-COR_W
  q
}
draw_correlation_column <- function(view,include_pair=FALSE) {
  q<-correlation_rows(view,include_pair)
  txt("Batch-run\ncorrelation",C_COR_X+COR_W/2,H-1.12,10.5,TRUE)
  for(i in seq_len(nrow(q))) txt(q$label[[i]],C_COR_X+COR_W/2,q$y_inches[[i]],9)
  txt("Rescaled cosine",C_COR_X+COR_W/2,.99,8.5)
}

if(VIEW %in% c("Combined","Real")) {
  # Original overlap initializer expects its ROOT as the first script argument.
  original_overlap<-readLines(file.path(SOURCE,"code/original/plot_overlap.R"),warn=FALSE)
  stop_at<-grep('^for\\(view in c\\("Combined","Real"\\)\\)',original_overlap)
  stopifnot(length(stop_at)==1L)
  prefix<-original_overlap[seq_len(stop_at-1L)]
  # Its nested original main source is the fixed-axis staging copy.
  prefix<-gsub('if(view!="Real") draw_metric_both(DOWN',
    'draw_correlation_column(view,TRUE); if(view!="Real") draw_metric_both(DOWN',
    prefix,fixed=TRUE)
  prefix<-gsub("Upper: unchanged 26-method ranks.",
    "Upper: updated 26-method ranks.",prefix,fixed=TRUE)
  prefix<-gsub(
    "Rank bar scale/colours unchanged (1–26); upper length=27−rank, lower length=3−local rank. Lower GT, DS and batch-run SD: not available.",
    "Rank scale unchanged (1–26); upper=27−rank, lower=3−local rank. Run correlation: rescaled cosine, one dataset/type; Combined 50:50.",
    prefix,fixed=TRUE)
  eval(parse(text=prefix),envir=.GlobalEnv)
  OUT<-FINAL_OUT
  old_define_layout<-define_layout
  define_layout<-function(view) {
    old_define_layout(view)
    C_COR_X<<-C_VAR_X+VAR_W+.08
    C_DS_X<<-C_DS_X+COR_STEP
    C_WIDTH<<-C_WIDTH+COR_STEP
    AC_WIDTH<<-AC_WIDTH+COR_STEP
  }
  registry<-list();audit<-list();error_audit<-list();pair_audit<-list();axis_audit<-list()
  mode<-"appended";H<-H_BASE+EXT;N<-26L;view<-VIEW
  rank<-read.csv(file.path(BASE,paste0("tables/accuracy_scores_ranks_",view,".csv")),check.names=FALSE)
  order<-rank$method;info<-base_info[match(order,base_info$method),]
  summary<-base_summary;active_view<-view;panels<-list();build_panels()
  # No dynamic axis extension; fixed axes already include the sole approved override.
  pair_panels<-make_pair_panels(view,panels)
  nsd<-read.csv(file.path(BASE,"tables/batch_SD_normalized_method_summary.csv"),check.names=FALSE)
  batch<-nsd[match(order,nsd$method),]
  batch$value<-batch[[if(view=="Combined") "combined_score" else "real_score"]]
  batch$label<-ifelse(is.finite(batch$value),ifelse(batch$value==0,"0",sprintf("%.3g",batch$value)),"")
  define_layout(view)
  stem<-if(view=="Combined") "Fig2_Combined_updated_20261214" else "SuppFig2_Real_updated_20261214"
  export(stem,function() draw_content(view),AC_WIDTH,view=view)
  d<-write_plotting(stem,view,TRUE)
  cq<-correlation_rows(view,TRUE);cq$figure<-stem
  d<-fill_bind(list(d,cq))
  write.csv(d,file.path(OUT,paste0(stem,"_plotting.csv")),row.names=FALSE,na="NA")
  write.csv(do.call(rbind,pair_audit),file.path(RUN,"tables/actual_pair_ggplot_layers.csv"),row.names=FALSE)
} else {
  stop_at<-grep("^for\\(active_view in cfg\\$figure_views",fixed_main)
  prefix<-fixed_main[seq_len(stop_at-1L)]
  prefix[grep("^PROJECT<-",prefix)]<-"PROJECT<-BASE"
  eval(parse(text=prefix),envir=.GlobalEnv)
  PROJECT<-RUN;OUT<-FINAL_OUT
  # Only the Simulation loop is executed, not any other figures or score logic.
  expressions<-parse(text=fixed_main)
  selected<-vapply(expressions,function(e)
    is.call(e)&&identical(e[[1]],as.name("for"))&&identical(e[[2]],as.name("active_view")),logical(1))
  stopifnot(sum(selected)==1L)
  loop_text<-paste(deparse(expressions[[which(selected)]][[4]],width.cutoff=500L),collapse="\n")
  replace_once<-function(text,from,to) {
    stopifnot(length(gregexpr(from,text,fixed=TRUE)[[1]])==1L,
      gregexpr(from,text,fixed=TRUE)[[1]][[1]]>0)
    gsub(from,to,text,fixed=TRUE)
  }
  loop_text<-replace_once(loop_text,"C_DS_X <- C_VAR_X + VAR_W + 0.08",
    "C_COR_X <- C_VAR_X + VAR_W + 0.08; C_DS_X <- C_COR_X + COR_W + 0.08")
  loop_text<-replace_once(loop_text,"AC_WIDTH <- C_X + C_WIDTH + PAD",
    "C_WIDTH <- C_WIDTH + COR_STEP; AC_WIDTH <- C_X + C_WIDTH + PAD")
  loop_text<-replace_once(loop_text,
    "plotting <- fill_bind(c(list(rr), frames, list(batch)))",
    "plotting <- fill_bind(c(list(rr), frames, list(batch), list(correlation_rows(active_view,FALSE))))")
  loop_text<-replace_once(loop_text,
    'name <- paste0("Accuracy_Methods_Primary_Secondary_AC_", active_view)',
    'name <- "SuppFig3_Simulation_updated_20261214"')
  loop_text<-replace_once(loop_text,'if (active_view != "Real")',
    'draw_correlation_column(active_view,FALSE); if (active_view != "Real")')
  loop_text<-gsub(
    "Simulation data only. Batch-run: lower = less relative variability; not raw SD. DS: downsampling GT correlation.",
    "Simulation data only. Batch-run: lower = less relative variability; not raw SD. DS: downsampling GT correlation. Run correlation: rescaled cosine, one dataset.",
    loop_text,fixed=TRUE)
  active_view<-"Simulation"
  eval(parse(text=loop_text),envir=.GlobalEnv)
  stem<-"SuppFig3_Simulation_updated_20261214"
}
stopifnot(N==26L,!any(c("TSvelo","RegVelo") %in% order))
write.csv(do.call(rbind,registry),file.path(RUN,"figure_index.csv"),row.names=FALSE)
write.csv(do.call(rbind,audit),file.path(RUN,"tables/actual_main26_ggplot_bars.csv"),row.names=FALSE)
write.csv(do.call(rbind,error_audit),file.path(RUN,"tables/actual_main26_ggplot_errorbars.csv"),row.names=FALSE)
writeLines(font,file.path(RUN,"logs/font_family.txt"))
capture.output(sessionInfo(),file=file.path(RUN,"logs/R_sessionInfo.txt"))
if(layout_id %in% dev.list()) dev.off(layout_id)
unlink(layout_file)
