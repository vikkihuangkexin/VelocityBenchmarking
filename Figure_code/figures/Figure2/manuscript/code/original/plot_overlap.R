#!/usr/bin/env Rscript
# Reuse the final R template's plotting helpers, geoms and physical dimensions.
argv <- commandArgs(trailingOnly=TRUE)
ROOT <- normalizePath(argv[[1]],mustWork=TRUE)
BASE <- file.path(ROOT,"reference/baseline26")
src <- readLines(file.path(BASE,"code/plot_main_figures.R"),warn=FALSE)
stop_at <- grep("^# Only the explicitly requested",src)
stopifnot(length(stop_at)==1L)
prefix <- src[seq_len(stop_at-1L)]
prefix[grep("^PROJECT<-",prefix)] <- "PROJECT<-BASE"
eval(parse(text=prefix),envir=.GlobalEnv)
PROJECT <- ROOT
OUT <- file.path(ROOT,"figures");dir.create(OUT,showWarnings=FALSE)
dir.create(file.path(ROOT,"logs"),showWarnings=FALSE)
library(jsonlite)
base_summary <- summary
base_info <- read.csv(file.path(BASE,"tables/method_information_verified.csv"),check.names=FALSE)
pair_info <- read.csv(file.path(ROOT,"reference/original28_method_information_verified.csv"),check.names=FALSE)
pair_summary <- read.csv(file.path(ROOT,"tables/metric_summary_for_R.csv"),check.names=FALSE)
pair_rank <- read.csv(file.path(ROOT,"tables/accuracy_scores_ranks_Real.csv"),check.names=FALSE)
pair_order <- pair_rank$method
stopifnot(identical(pair_order,c("TSvelo","RegVelo")) || identical(pair_order,c("RegVelo","TSvelo")))
pair_info <- pair_info[match(pair_order,pair_info$method),]
pair_consistency <- read.csv(file.path(ROOT,"tables/category_scores_ranks.csv"),check.names=FALSE)
pair_consistency <- pair_consistency[pair_consistency$category=="Consistency",]
H_BASE <- H
ROW_H <- (H_BASE-2.55)/(26+.2)
PAIR_BODY_H <- ROW_H*(2+.2)
H_PAIR <- 2.55+PAIR_BODY_H
EXT <- 2*ROW_H+.45
VAR_W <- 1.16
old_row_positions <- row_positions
row_positions <- function(n=N,h=H) {
 if(n==26L) old_row_positions(26,H_BASE)+if(mode=="appended") EXT else 0
 else old_row_positions(2,H_PAIR)
}
fill_bind <- function(frames) {
 cols<-unique(unlist(lapply(frames,names)))
 do.call(rbind,lapply(frames,function(d){for(c in setdiff(cols,names(d))) d[[c]]<-NA;d[,cols]}))
}
# Import the exact final method-table function; only its row-height expression
# is fixed to the original physical row height when the device is extended.
i1<-grep("^draw_methods_table<-function",src)
i2<-grep("^for\\(active_view in cfg\\$figure_views",src)
method_function<-src[i1:(i2-1L)]
method_function<-gsub("rowh<-(H-2.55)/(N+.2)","rowh<-ROW_H",method_function,fixed=TRUE)
eval(parse(text=method_function),envir=.GlobalEnv)

table_pair <- function() {
 yy<-row_positions(2,H_PAIR)
 starts<-A_X+c(0,cumsum(A_COL_W)[-length(A_COL_W)]);centers<-starts+A_COL_W/2
 for(i in seq_len(2)) {
  if(i%%2L==1L) box(A_X+A_WIDTH/2,yy[[i]],A_WIDTH,ROW_H*.98,"grey96",NA)
  txt(pair_info$method[[i]],starts[[1]]+.04,yy[[i]],9,TRUE,"left")
  txt(pair_info$Platform[[i]],centers[[2]],yy[[i]],8)
  txt(pair_info[["DL?"]][[i]],centers[[3]],yy[[i]],7.2)
  txt(pair_info$Input[[i]],centers[[4]],yy[[i]],7.2)
  txt(pair_info[["Additional input"]][[i]],centers[[5]],yy[[i]],7.2)
 }
}
extend_shared_axes <- function(view) {
 # User-approved exception: minimally extend ONLY these two raw metric axes.
 for(m in c("Angle consistency","CBDir")) {
  key<-paste(view,m,sep="|");q<-panels[[key]];old<-q$range
  pp<-pair_summary[pair_summary$metric==m,]
  required<-range(c(old,pp$real_raw_mean-pp$real_raw_se,pp$real_raw_mean+pp$real_raw_se))
  rr<-old
  if(required[[1]]<old[[1]]) rr[[1]]<-required[[1]]-.02*diff(required)
  if(required[[2]]>old[[2]]) rr[[2]]<-required[[2]]+.02*diff(required)
  d<-q$data;d$method_factor<-factor(d$method,levels=rev(order))
  p<-ggplot(d,aes(x=method_factor,y=value,fill=method_factor))+
   geom_bar(data=d[is.finite(d$value),],stat="identity",color="black",linewidth=.5)+
   geom_errorbar(data=d[is.finite(d$value)&is.finite(d$se),],aes(ymin=value-se,ymax=value+se),
    width=.2,color="black",linewidth=.4)+
   scale_fill_manual(values=colors,drop=FALSE)+scale_x_discrete(limits=rev(order),drop=FALSE)+
   scale_y_continuous(limits=rr,expand=expansion(mult=0))+coord_flip()+
   theme_minimal(base_family=font)+theme(panel.grid=element_blank(),axis.text=element_blank(),
    axis.title=element_blank(),legend.position="none")
  if(anyNA(d$value)) p<-p+geom_text(data=d[is.na(d$value),],
   aes(x=method_factor,y=0,label="NA"),inherit.aes=FALSE,size=3,family=font,hjust=0)
  if(any(d$value==0,na.rm=TRUE)) p<-p+geom_text(data=d[is.finite(d$value)&d$value==0,],
   aes(x=method_factor,y=0,label="0"),inherit.aes=FALSE,size=3,family=font,hjust=0)
  b<-ggplot_build(p);g<-ggplotGrob(p)
  panels[[key]]<<-list(grob=g$grobs[[which(g$layout$name=="panel")]],range=rr,data=d)
  axis_audit[[length(axis_audit)+1L]]<<-data.frame(view=view,metric=m,
   original_min=old[[1]],original_max=old[[2]],new_min=rr[[1]],new_max=rr[[2]],
   reason="user-approved minimal expansion to include paired-real mean +/- SE; 2% edge clearance")
 }
}
make_pair_panels <- function(view,base_panels) {
 out<-list()
 for(m in c(PRIMARY,CONSISTENCY)) {
  if(m=="Ground-truth correlation") next
  d<-pair_summary[pair_summary$metric==m,]
  d<-d[match(pair_order,d$method),]
  d$value<-d$real_raw_mean;d$se<-d$real_raw_se
  d$hex<-unname(colors[d$method]);d$method_factor<-factor(d$method,levels=rev(pair_order))
  rr<-base_panels[[paste(view,m,sep="|")]]$range
  stopifnot(length(rr)==2,all(d$value-d$se>=rr[[1]]),all(d$value+d$se<=rr[[2]]))
  # Exact final-template geoms; the pair and upper26 use identical axes.
  p<-ggplot(d,aes(x=method_factor,y=value,fill=method_factor))+
   geom_bar(stat="identity",color="black",linewidth=.5)+
   geom_errorbar(aes(ymin=value-se,ymax=value+se),width=.2,color="black",linewidth=.4)+
   scale_fill_manual(values=colors,drop=FALSE)+
   scale_x_discrete(limits=rev(pair_order),drop=FALSE)+
   scale_y_continuous(limits=rr,expand=expansion(mult=0))+
   coord_flip()+theme_minimal(base_family=font)+
   theme(panel.grid=element_blank(),axis.text=element_blank(),axis.title=element_blank(),legend.position="none")
  b<-ggplot_build(p);g<-ggplotGrob(p)
  body<-g$grobs[[which(g$layout$name=="panel")]]
  stopifnot(max(abs(b$layout$panel_params[[1]]$x.range-rr))<1e-12)
  d$view<-"Real";d$reference_group<-"paired2_real";d$display_context<-view
  out[[m]]<-list(grob=body,range=rr,data=d)
  layer<-b$data[[1]];el<-b$data[[2]]
  pair_audit[[length(pair_audit)+1L]]<<-data.frame(
   display_context=view,metric=m,method=pair_order[3-as.integer(layer$x)],
   actual_mean=ifelse(layer$ymin<0,layer$ymin,layer$ymax),actual_fill=layer$fill,
   lower=el$ymin,upper=el$ymax,cap_width=el$xmax-el$xmin,
   scale_min=rr[[1]],scale_max=rr[[2]])
 }
 out
}
draw_metric_both <- function(metric,view,x,title_override=NULL) {
 label<-if(is.null(title_override)) title_names[[metric]] else title_override
 txt(label,x+METRIC_W/2,H-1.12,12,TRUE)
 if(mode=="appended") {
  q<-panels[[paste(view,metric,sep="|")]]
  pushViewport(viewport(x=unit(x,"in"),y=unit(1.15+EXT,"in"),width=unit(METRIC_W,"in"),
   height=unit(H_BASE-2.55,"in"),just=c("left","bottom"),clip="on"))
  grid.draw(q$grob);popViewport()
 }
 if(metric %in% names(pair_panels)) {
  q2<-pair_panels[[metric]]
  pushViewport(viewport(x=unit(x,"in"),y=unit(1.15,"in"),width=unit(METRIC_W,"in"),
   height=unit(PAIR_BODY_H,"in"),just=c("left","bottom"),clip="on"))
  grid.draw(q2$grob);popViewport()
  rr<-q2$range
 } else {
  for(yy in row_positions(2,H_PAIR)) txt("NA",x+METRIC_W/2,yy,9)
  rr<-panels[[paste(view,metric,sep="|")]]$range
 }
 ticks<-pretty(rr,n=3);ticks<-ticks[ticks>=rr[[1]]&ticks<=rr[[2]]]
 for(t in ticks) txt(format(t,trim=TRUE,digits=3),x+METRIC_W*(t-rr[[1]])/diff(rr),.99,10)
}
draw_rank_both <- function(x) {
 txt("Accuracy\nrank",x+RANK_W/2,H-1.12,12,TRUE)
 if(mode=="appended") {
  yy<-row_positions(26,H_BASE)
  for(i in seq_len(26)) {
   v<-rank$Accuracy_reversed_rank[[i]];w<-(RANK_W-.23)*v/26
   box(x+.18+w/2,yy[[i]],w,ROW_H*.9,rank_cols(v),"black",.5)
   txt(format(rank$Accuracy_rank[[i]],trim=TRUE),x+.1,yy[[i]],9)
  }
 }
 yy<-row_positions(2,H_PAIR)
 for(i in seq_len(2)) {
  v<-pair_rank$Accuracy_reversed_rank[[i]];w<-(RANK_W-.23)*v/26
  box(x+.18+w/2,yy[[i]],w,ROW_H*.9,rank_cols(v),"black",.5)
  txt(format(pair_rank$Accuracy_rank[[i]],trim=TRUE),x+.1,yy[[i]],9)
 }
 txt(if(mode=="appended") "27 / 3 − rank" else "3 − local rank",x+RANK_W/2,.99,9)
}
define_layout <- function(view) {
 pm<<-if(view=="Real") PRIMARY[PRIMARY!="Ground-truth correlation"] else PRIMARY
 A_X<<-.12;A_COL_W<<-c(method=1.78,platform=.78,dl=.72,input=.82,additional=1.42)
 A_WIDTH<<-sum(A_COL_W);B_X<<-A_X+A_WIDTH+GAP;B_RANK_X<<-B_X
 B_PRIMARY_X<<-B_RANK_X+RANK_W+GAP
 B_WIDTH<<-RANK_W+GAP+block_span(length(pm));C_X<<-B_X+B_WIDTH+GAP
 C_CONS_X<<-C_X;C_VAR_X<<-C_CONS_X+block_span(length(CONSISTENCY))+GAP
 C_DS_X<<-C_VAR_X+VAR_W+.08
 C_WIDTH<<-block_span(length(CONSISTENCY))+GAP+VAR_W+
  if(view=="Real") 0 else .08+METRIC_W
 AC_WIDTH<<-C_X+C_WIDTH+PAD
}
draw_content <- function(view,include_footer=TRUE) {
 if(mode=="appended") draw_methods_table() else {
  # Same final-template table headers with the two independent method rows.
  saved_info<-info;saved_N<-N
  info<<-pair_info;N<<-2L;draw_methods_table();N<<-saved_N;info<<-saved_info
 }
 if(mode=="appended") table_pair()
 box(B_X+B_WIDTH/2,H-.42,B_WIDTH,.33,"#B75A5E",NA)
 txt("b.  Primary scientific metrics",B_X+B_WIDTH/2,H-.42,13,TRUE,col="white")
 box(B_PRIMARY_X+block_span(length(pm))/2,H-.73,block_span(length(pm)),.28,"#E6C1C3",NA)
 txt(paste0("Directional accuracy — ",view),B_PRIMARY_X+block_span(length(pm))/2,H-.73,11,TRUE)
 box(C_X+C_WIDTH/2,H-.42,C_WIDTH,.33,"#5D9EA3",NA)
 txt("c.  Secondary scientific metrics",C_X+C_WIDTH/2,H-.42,13,TRUE,col="white")
 cw<-block_span(length(CONSISTENCY))
 box(C_CONS_X+cw/2,H-.73,cw,.28,"#C9D8D8",NA)
 txt("Consistency",C_CONS_X+cw/2,H-.73,11,TRUE)
 sw<-C_X+C_WIDTH-C_VAR_X
 box(C_VAR_X+sw/2,H-.73,sw,.28,"#B8A6CC",NA)
 txt("Stability",C_VAR_X+sw/2,H-.73,11,TRUE)
 draw_rank_both(B_RANK_X)
 primary_titles<-c("Angle\nconsistency (%)","CBDir","Transition\nscore","Ground-truth\ncorrelation")
 for(j in seq_along(pm)) draw_metric_both(pm[[j]],view,B_PRIMARY_X+(j-1)*STEP,primary_titles[[j]])
 for(j in seq_along(CONSISTENCY)) draw_metric_both(CONSISTENCY[[j]],view,C_CONS_X+(j-1)*STEP)
 txt("Batch-run\nrelative SD",C_VAR_X+VAR_W/2,H-1.12,10.5,TRUE)
 if(mode=="appended") {
  yy<-row_positions(26,H_BASE)
  for(i in seq_len(26)) txt(if(nzchar(batch$label[[i]])) batch$label[[i]] else "NA",
   C_VAR_X+VAR_W/2,yy[[i]],9)
 }
 for(yy in row_positions(2,H_PAIR)) txt("NA",C_VAR_X+VAR_W/2,yy,9)
 if(view!="Real") draw_metric_both(DOWN,view,C_DS_X,"DS")
 if(mode=="appended") {
  sep<-1.15+PAIR_BODY_H+.36
  grid.lines(x=unit(c(A_X,AC_WIDTH-PAD),"in"),y=unit(c(sep,sep),"in"),gp=gpar(col="black",lwd=.6))
  txt("TSvelo versus RegVelo | real shared datasets | directional n=26; Consistency n=29 | independent two-method ranks",
   AC_WIDTH/2,sep-.19,8.5,TRUE)
 }
 if(include_footer) {
  if(mode=="appended") {
   txt("Upper: unchanged 26-method ranks. Lower: independent paired-real ranks (1–2), not comparable with upper ranks. Bars: raw mean ± dataset SE.",
    AC_WIDTH/2,.62,8.5)
   txt("Rank bar scale/colours unchanged (1–26); upper length=27−rank, lower length=3−local rank. Lower GT, DS and batch-run SD: not available.",
    AC_WIDTH/2,.38,8.5)
  } else {
   txt("TSvelo versus RegVelo | real data, shared datasets | directional n=26; Consistency n=29 | raw means ± dataset SE",
    AC_WIDTH/2,.62,8.5)
   txt("Independent two-method Accuracy ranks; bar length=3−local rank on unchanged 1–26 scale. Batch-run SD: not available. GRNs not changed.",
    AC_WIDTH/2,.38,8.5)
  }
 }
}
write_plotting <- function(stem,view,include_base) {
 ff<-list()
 if(include_base) {
  for(m in c(pm,CONSISTENCY,if(view!="Real") DOWN else character(0))) {
   d<-panels[[paste(view,m,sep="|")]]$data
   d$reference_group<-"original26";d$source_view<-view;d$display_context<-view
   d$local_row<-seq_len(26);d$y_inches<-row_positions(26,H_BASE)
   d$plot_role<-"metric";ff[[length(ff)+1L]]<-d
  }
  rr<-rank;rr$reference_group<-"original26";rr$plot_role<-"rank"
  rr$source_view<-view;rr$display_context<-view;rr$local_row<-seq_len(26)
  rr$y_inches<-row_positions(26,H_BASE);ff[[length(ff)+1L]]<-rr
  meta<-info;meta$reference_group<-"original26";meta$plot_role<-"method_metadata"
  meta$source_view<-view;meta$display_context<-view;meta$local_row<-seq_len(26)
  meta$y_inches<-row_positions(26,H_BASE);ff[[length(ff)+1L]]<-meta
  sb<-batch;sb$reference_group<-"original26";sb$plot_role<-"normalized_SD"
  sb$metric<-"Standardized batch variability";sb$source_view<-view;sb$display_context<-view
  sb$local_row<-seq_len(26);sb$y_inches<-row_positions(26,H_BASE)
  sb$PDF_x_center_points<-(C_VAR_X+VAR_W/2)*72;ff[[length(ff)+1L]]<-sb
 }
 for(m in names(pair_panels)) {
  d<-pair_panels[[m]]$data;d$source_view<-"Real";d$local_row<-seq_len(2)
  d$y_inches<-row_positions(2,H_PAIR);d$plot_role<-"metric"
  ff[[length(ff)+1L]]<-d
 }
 rr<-pair_rank;rr$reference_group<-"paired2_real";rr$plot_role<-"rank"
 rr$source_view<-"Real";rr$display_context<-view;rr$local_row<-seq_len(2)
 rr$y_inches<-row_positions(2,H_PAIR);ff[[length(ff)+1L]]<-rr
 meta<-pair_info;meta$reference_group<-"paired2_real";meta$plot_role<-"method_metadata"
 meta$source_view<-"Real";meta$display_context<-view;meta$local_row<-seq_len(2)
 meta$y_inches<-row_positions(2,H_PAIR);ff[[length(ff)+1L]]<-meta
 for(m in c("Standardized batch variability",if(view!="Real") c("Ground-truth correlation",DOWN) else character(0))) {
  missing<-data.frame(method=pair_order,metric=m,value=NA_real_,se=NA_real_,label="NA",
   reference_group="paired2_real",source_view="Real",display_context=view,
   plot_role=if(m=="Standardized batch variability") "normalized_SD" else "not_available",
   local_row=seq_len(2),y_inches=row_positions(2,H_PAIR),
   unavailable_reason="No paired real input supplied; not imputed")
  if(m=="Standardized batch variability") missing$PDF_x_center_points<-(C_VAR_X+VAR_W/2)*72
  ff[[length(ff)+1L]]<-missing
 }
 d<-fill_bind(ff);d$figure<-stem;d$PDF_y_center_points<-(H-d$y_inches)*72
 d$rank_scale_denominator<-26;d$rank_color_min<-1;d$rank_color_max<-26
 d$rank_panel_left_inches<-ifelse(d$plot_role=="rank",B_RANK_X,NA_real_)
 d$rank_label_x_inches<-ifelse(d$plot_role=="rank",B_RANK_X+.1,NA_real_)
 metric_positions<-c(setNames(B_PRIMARY_X+(seq_along(pm)-1)*STEP,pm),
  setNames(C_CONS_X+(seq_along(CONSISTENCY)-1)*STEP,CONSISTENCY),
  if(view!="Real") setNames(C_DS_X,DOWN) else numeric(0))
 d$panel_left_inches<-unname(metric_positions[d$metric])
 d$panel_width_inches<-ifelse(d$plot_role=="metric",METRIC_W,NA_real_)
 d$scale_min<-NA_real_;d$scale_max<-NA_real_
 for(i in which(d$plot_role=="metric")) {
  q<-if(d$reference_group[[i]]=="original26") panels[[paste(view,d$metric[[i]],sep="|")]] else pair_panels[[d$metric[[i]]]]
  d$scale_min[[i]]<-q$range[[1]];d$scale_max[[i]]<-q$range[[2]]
 }
 write.csv(d,file.path(OUT,paste0(stem,"_plotting.csv")),row.names=FALSE,na="NA")
 d
}
export <- function(stem,draw,width,height=H,view,panel="combined") {
 base<-file.path(OUT,stem)
 with_device<-function(open){open();id<-dev.cur();on.exit(if(id %in% dev.list()) dev.off(id));grid.newpage();draw()}
 for(ext in c("pdf","svg")) {
  tmp<-tempfile(fileext=paste0(".",ext))
  if(ext=="pdf") with_device(function() cairo_pdf(tmp,width=width,height=height,family=font)) else
   with_device(function() svglite::svglite(tmp,width=width,height=height,system_fonts=list(sans=font)))
  writeBin(readBin(tmp,"raw",n=file.info(tmp)$size),paste0(base,".",ext));unlink(tmp)
 }
 tmp<-tempfile(fileext=".png")
 with_device(function() png(tmp,width=width,height=height,units="in",res=300,type="cairo-png",family=font))
 writeBin(png::writePNG(png::readPNG(tmp,native=TRUE),target=raw(),dpi=300),paste0(base,".png"));unlink(tmp)
 registry[[length(registry)+1L]]<<-data.frame(figure=stem,view=view,panel=panel,width_inches=width,height_inches=height,
  n_rows=if(mode=="appended") 28 else 2,origin="new independent paired-real comparison")
}
export_set <- function(stem,view) {
 export(stem,function() draw_content(view),AC_WIDTH,view=view)
 all_plotting<-write_plotting(stem,view,mode=="appended")
 ranges<-list(A=c(0,A_X+A_WIDTH+GAP/2),B=c(B_X-GAP/2,B_X+B_WIDTH+GAP/2),
              C=c(C_X-GAP/2,AC_WIDTH))
 for(k in names(ranges)) {
  span<-ranges[[k]];left<-span[[1]];width<-diff(span)
  draw_crop<-local({l<-left;v<-view;function(){
   pushViewport(viewport(x=unit(-l,"in"),y=unit(0,"in"),width=unit(AC_WIDTH,"in"),height=unit(H,"in"),
    just=c("left","bottom"),clip="on"))
   draw_content(v,include_footer=FALSE);popViewport()
  }})
  export(paste0(stem,"_panel_",k),draw_crop,width,view=view,panel=k)
  keep<-switch(k,A=all_plotting$plot_role=="method_metadata",
   B=all_plotting$plot_role=="rank"|all_plotting$metric %in% PRIMARY,
   C=all_plotting$plot_role=="normalized_SD"|all_plotting$metric %in% c(CONSISTENCY,DOWN))
  dd<-all_plotting[which(keep),];dd$figure<-paste0(stem,"_panel_",k)
  dd$panel_left_inches<-dd$panel_left_inches-left
  dd$rank_panel_left_inches<-dd$rank_panel_left_inches-left
  dd$rank_label_x_inches<-dd$rank_label_x_inches-left
  dd$PDF_x_center_points<-dd$PDF_x_center_points-left*72
  write.csv(dd,file.path(OUT,paste0(stem,"_panel_",k,"_plotting.csv")),row.names=FALSE,na="NA")
 }
}
registry<-list();audit<-list();error_audit<-list();pair_audit<-list();axis_audit<-list()
for(view in c("Combined","Real")) {
 mode<-"appended";H<-H_BASE+EXT;N<-26L
 rank<-read.csv(file.path(BASE,paste0("tables/accuracy_scores_ranks_",view,".csv")),check.names=FALSE)
 order<-rank$method;info<-base_info[match(order,base_info$method),]
 summary<-base_summary;active_view<-view;panels<-list();build_panels()
 extend_shared_axes(view)
 pair_panels<-make_pair_panels(view,panels)
 nsd<-read.csv(file.path(BASE,"tables/batch_SD_normalized_method_summary.csv"),check.names=FALSE)
 batch<-nsd[match(order,nsd$method),]
 batch$value<-batch[[if(view=="Combined") "combined_score" else "real_score"]]
 batch$label<-ifelse(is.finite(batch$value),ifelse(batch$value==0,"0",sprintf("%.3g",batch$value)),"")
 define_layout(view)
 export_set(paste0("scRNA26_plus_pair_",view),view)
}
# Standalone pair uses the same approved axes as the appended Real figure.
mode<-"pair";H<-H_PAIR;N<-26L;view<-"Real"
pair_panels<-make_pair_panels("Real",panels)
define_layout("Real")
export_set("TSvelo_RegVelo_shared_Real","Real")
# Independent Consistency rank panel, matching the final rank-bar geom and
# unchanged 1..26 display scale; it is never included in Accuracy.
cs<-pair_consistency[match(pair_order,pair_consistency$method),]
export("TSvelo_RegVelo_Consistency_rank",function() {
 heading("Consistency",LABEL_W,RANK_W,"Real, n=29",h=H_PAIR,fill="#C9D8D8")
 yy<-row_positions(2,H_PAIR)
 txt("Consistency\nrank",LABEL_W+RANK_W/2,H_PAIR-1.12,12,TRUE)
 for(i in seq_len(2)) {
  txt(pair_order[[i]],.08,yy[[i]],14,TRUE,"left")
  v<-cs$reversed_rank[[i]];w<-(RANK_W-.23)*v/26
  box(LABEL_W+.18+w/2,yy[[i]],w,ROW_H*.9,rank_cols(v),"black",.5)
  txt(format(cs$rank[[i]],trim=TRUE),LABEL_W+.1,yy[[i]],9)
 }
 txt("3 − local rank",LABEL_W+RANK_W/2,.99,9)
 txt("Independent rank; unchanged 1–26 display scale.",(LABEL_W+RANK_W+PAD)/2,.54,8)
},LABEL_W+RANK_W+PAD,height=H_PAIR,view="Real",panel="Consistency rank")
write.csv(cs,file.path(OUT,"TSvelo_RegVelo_Consistency_rank_plotting.csv"),row.names=FALSE)
write.csv(do.call(rbind,registry),file.path(ROOT,"figure_index.csv"),row.names=FALSE)
write.csv(do.call(rbind,audit),file.path(ROOT,"tables/actual_original26_ggplot_bars.csv"),row.names=FALSE)
write.csv(do.call(rbind,error_audit),file.path(ROOT,"tables/actual_original26_ggplot_errorbars.csv"),row.names=FALSE)
write.csv(do.call(rbind,pair_audit),file.path(ROOT,"tables/actual_pair_ggplot_layers.csv"),row.names=FALSE)
write.csv(do.call(rbind,axis_audit),file.path(ROOT,"tables/axis_range_changes.csv"),row.names=FALSE)
writeLines(font,file.path(ROOT,"logs/font_family.txt"))
capture.output(sessionInfo(),file=file.path(ROOT,"logs/R_sessionInfo.txt"))
if(layout_id %in% dev.list()) dev.off(layout_id);unlink(layout_file)
message("Rendered appended Combined/Real, standalone pair and single panels.")
